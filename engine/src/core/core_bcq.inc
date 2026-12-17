/* =========================================================================
 * BCQ (BC-250-native XCOAL weight format) container & HF tokenizer loader.
 *
 * Detects a model directory containing bcq.json (no new CLI flags), validates
 * format_version / arch / codec IDs (refusing unknown codec IDs), loads:
 *   - tokenizer.json (+ chat_template.jinja + config.json + generation_config.json)
 *   - raw F32/F16/BF16 trunk tensors into a compact ~11 MiB host arena
 *     (converting A_log -> -exp(A_log) and ple.conv1d F32 -> BF16 on load)
 *   - quantized dense trunk tensors + merged [260, 8192] HC down+inject +
 *     lm_head into vk_16_bcq's DEVICE_LOCAL arena
 *   - 40 x experts_LL.safetensors (one at a time -> VRAM -> munmap)
 *   - host-mmap'd BF16 embed_tokens (head.safetensors) and ple_ngram.bin (q4/q8)
 * ========================================================================= */

/* Forward helper p36_tensor_is_bcq is defined in core_00_f16_to_f32.inc. */

static bool p36_bcq_is_dir(const char *path) {
    struct stat st;
    if (!path || !path[0]) return false;
    if (stat(path, &st) != 0 || !S_ISDIR(st.st_mode)) return false;
    size_t len = strlen(path);
    char *manifest = xmalloc(len + 16);
    snprintf(manifest, len + 16, "%s/bcq.json", path);
    bool ok = (stat(manifest, &st) == 0 && S_ISREG(st.st_mode));
    free(manifest);
    return ok;
}

static uint16_t p36_f32_to_bf16_rne(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u); /* NaN */
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

/* ---- Compact streaming JSON cursor (RFC 8259, full \uXXXX + surrogate UTF-8) ---- */
typedef struct {
    const char *p;
    const char *end;
} bcq_jcur;

static void bcq_j_ws(bcq_jcur *c) {
    while (c->p < c->end) {
        unsigned char ch = (unsigned char)*c->p;
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') c->p++;
        else break;
    }
}

static bool bcq_j_eat(bcq_jcur *c, char ch) {
    bcq_j_ws(c);
    if (c->p < c->end && *c->p == ch) { c->p++; return true; }
    return false;
}

static bool bcq_j_hex4(const char *p, uint32_t *out) {
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        unsigned char ch = (unsigned char)p[i];
        uint32_t d;
        if (ch >= '0' && ch <= '9') d = ch - '0';
        else if (ch >= 'a' && ch <= 'f') d = 10u + (ch - 'a');
        else if (ch >= 'A' && ch <= 'F') d = 10u + (ch - 'A');
        else return false;
        v = (v << 4) | d;
    }
    *out = v;
    return true;
}

static void bcq_utf8_append(char **buf, size_t *len, size_t *cap, uint32_t cp) {
    if (*len + 5 > *cap) {
        *cap = (*cap ? *cap * 2 : 256);
        while (*len + 5 > *cap) *cap *= 2;
        *buf = xrealloc(*buf, *cap);
    }
    char *o = *buf + *len;
    if (cp <= 0x7Fu) {
        *o++ = (char)cp;
    } else if (cp <= 0x7FFu) {
        *o++ = (char)(0xC0u | (cp >> 6));
        *o++ = (char)(0x80u | (cp & 0x3Fu));
    } else if (cp <= 0xFFFFu) {
        *o++ = (char)(0xE0u | (cp >> 12));
        *o++ = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        *o++ = (char)(0x80u | (cp & 0x3Fu));
    } else {
        *o++ = (char)(0xF0u | (cp >> 18));
        *o++ = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        *o++ = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        *o++ = (char)(0x80u | (cp & 0x3Fu));
    }
    *len = (size_t)(o - *buf);
}

/* Read a JSON string into a reusable growable buffer (*buf / *cap). NUL-terminates. */
static bool bcq_j_str_buf(bcq_jcur *c, char **buf, size_t *cap, size_t *out_len) {
    bcq_j_ws(c);
    if (c->p >= c->end || *c->p != '"') return false;
    c->p++;
    size_t len = 0;
    while (c->p < c->end) {
        unsigned char ch = (unsigned char)*c->p++;
        if (ch == '"') {
            if (len + 1 > *cap) {
                *cap = (*cap ? *cap * 2 : 256);
                while (len + 1 > *cap) *cap *= 2;
                *buf = xrealloc(*buf, *cap);
            }
            (*buf)[len] = '\0';
            if (out_len) *out_len = len;
            return true;
        }
        if (ch == '\\') {
            if (c->p >= c->end) return false;
            unsigned char e = (unsigned char)*c->p++;
            uint32_t cp = 0;
            bool is_u = false;
            switch (e) {
            case '"':  ch = '"';  break;
            case '\\': ch = '\\'; break;
            case '/':  ch = '/';  break;
            case 'b':  ch = '\b'; break;
            case 'f':  ch = '\f'; break;
            case 'n':  ch = '\n'; break;
            case 'r':  ch = '\r'; break;
            case 't':  ch = '\t'; break;
            case 'u': {
                if (c->end - c->p < 4 || !bcq_j_hex4(c->p, &cp)) return false;
                c->p += 4;
                if (cp >= 0xD800u && cp <= 0xDBFFu &&
                    c->end - c->p >= 6 && c->p[0] == '\\' && c->p[1] == 'u') {
                    uint32_t lo = 0;
                    if (bcq_j_hex4(c->p + 2, &lo) && lo >= 0xDC00u && lo <= 0xDFFFu) {
                        c->p += 6;
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                    }
                }
                is_u = true;
                break;
            }
            default: return false;
            }
            if (is_u) {
                bcq_utf8_append(buf, &len, cap, cp);
                continue;
            }
        }
        if (len + 2 > *cap) {
            *cap = (*cap ? *cap * 2 : 256);
            while (len + 2 > *cap) *cap *= 2;
            *buf = xrealloc(*buf, *cap);
        }
        (*buf)[len++] = (char)ch;
    }
    return false;
}

static bool bcq_j_str_fixed(bcq_jcur *c, char *out, size_t out_sz) {
    char *tmp = NULL;
    size_t cap = 0, len = 0;
    if (!bcq_j_str_buf(c, &tmp, &cap, &len)) { free(tmp); return false; }
    if (len >= out_sz) { free(tmp); return false; }
    memcpy(out, tmp, len + 1);
    free(tmp);
    return true;
}

static bool bcq_j_i64(bcq_jcur *c, int64_t *out) {
    bcq_j_ws(c);
    if (c->p >= c->end) return false;
    char *endp = NULL;
    long long v = strtoll(c->p, &endp, 10);
    if (endp == c->p) return false;
    c->p = endp;
    *out = (int64_t)v;
    return true;
}

static bool bcq_j_f64(bcq_jcur *c, double *out) {
    bcq_j_ws(c);
    if (c->p >= c->end) return false;
    char *endp = NULL;
    double v = strtod(c->p, &endp);
    if (endp == c->p) return false;
    c->p = endp;
    *out = v;
    return true;
}

static bool bcq_j_bool(bcq_jcur *c, bool *out) {
    bcq_j_ws(c);
    if (c->end - c->p >= 4 && memcmp(c->p, "true", 4) == 0) { c->p += 4; *out = true; return true; }
    if (c->end - c->p >= 5 && memcmp(c->p, "false", 5) == 0) { c->p += 5; *out = false; return true; }
    return false;
}

static bool bcq_j_null(bcq_jcur *c) {
    bcq_j_ws(c);
    if (c->end - c->p >= 4 && memcmp(c->p, "null", 4) == 0) { c->p += 4; return true; }
    return false;
}

static bool bcq_j_skip(bcq_jcur *c) {
    bcq_j_ws(c);
    if (c->p >= c->end) return false;
    char ch = *c->p;
    if (ch == '"') {
        c->p++;
        while (c->p < c->end) {
            char x = *c->p++;
            if (x == '"') return true;
            if (x == '\\') { if (c->p >= c->end) return false; c->p++; }
        }
        return false;
    }
    if (ch == '{') {
        c->p++;
        if (bcq_j_eat(c, '}')) return true;
        for (;;) {
            if (!bcq_j_skip(c) || !bcq_j_eat(c, ':') || !bcq_j_skip(c)) return false;
            if (bcq_j_eat(c, ',')) continue;
            return bcq_j_eat(c, '}');
        }
    }
    if (ch == '[') {
        c->p++;
        if (bcq_j_eat(c, ']')) return true;
        for (;;) {
            if (!bcq_j_skip(c)) return false;
            if (bcq_j_eat(c, ',')) continue;
            return bcq_j_eat(c, ']');
        }
    }
    if (ch == 't') { if (c->end - c->p < 4 || memcmp(c->p, "true", 4) != 0) return false; c->p += 4; return true; }
    if (ch == 'f') { if (c->end - c->p < 5 || memcmp(c->p, "false", 5) != 0) return false; c->p += 5; return true; }
    if (ch == 'n') { if (c->end - c->p < 4 || memcmp(c->p, "null", 4) != 0) return false; c->p += 4; return true; }
    if (ch == '-' || (ch >= '0' && ch <= '9')) {
        char *endp = NULL;
        (void)strtod(c->p, &endp);
        if (endp == c->p) return false;
        c->p = endp;
        return true;
    }
    return false;
}

static char *bcq_read_file(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz < 0 || fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return NULL; }
    char *buf = xmalloc((size_t)sz + 1);
    size_t nr = sz ? fread(buf, 1, (size_t)sz, fp) : 0;
    fclose(fp);
    buf[nr] = '\0';
    if (out_len) *out_len = nr;
    return buf;
}

/* ---- Safetensors mmap reader ---- */
typedef struct {
    char *name;
    char dtype[16];
    uint64_t off_start;
    uint64_t off_end;
    uint64_t shape[4];
    uint32_t ndim;
} bcq_st_entry;

typedef struct {
    int fd;
    const uint8_t *map;
    uint64_t file_size;
    uint64_t data_base;
    bcq_st_entry *entries;
    uint32_t n_entries;
    uint32_t cap;
} bcq_st_file;

static void bcq_st_close(bcq_st_file *st, bool drop_cache) {
    if (!st) return;
    if (st->map) {
#ifdef MADV_DONTNEED
        if (drop_cache) madvise((void *)st->map, (size_t)st->file_size, MADV_DONTNEED);
#endif
        munmap((void *)st->map, (size_t)st->file_size);
    }
    if (st->fd >= 0) {
#ifdef POSIX_FADV_DONTNEED
        if (drop_cache) (void)posix_fadvise(st->fd, 0, (off_t)st->file_size, POSIX_FADV_DONTNEED);
#endif
        close(st->fd);
    }
    for (uint32_t i = 0; i < st->n_entries; i++) free(st->entries[i].name);
    free(st->entries);
    memset(st, 0, sizeof(*st));
    st->fd = -1;
}

static bool bcq_st_open(bcq_st_file *st, const char *path) {
    memset(st, 0, sizeof(*st));
    st->fd = -1;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return false;
    struct stat sb;
    if (fstat(fd, &sb) != 0 || sb.st_size < 16) { close(fd); return false; }
    void *map = mmap(NULL, (size_t)sb.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) { close(fd); return false; }
    st->fd = fd;
    st->map = (const uint8_t *)map;
    st->file_size = (uint64_t)sb.st_size;
    uint64_t hdr_len = 0;
    memcpy(&hdr_len, st->map, 8);
    if (hdr_len == 0 || 8u + hdr_len > st->file_size) { bcq_st_close(st, false); return false; }
    st->data_base = 8u + hdr_len;

    bcq_jcur c = { (const char *)(st->map + 8u), (const char *)(st->map + st->data_base) };
    if (!bcq_j_eat(&c, '{')) { bcq_st_close(st, false); return false; }
    char *kbuf = NULL, *fbuf = NULL;
    size_t kcap = 0, klen = 0, fcap = 0, flen = 0;
    if (!bcq_j_eat(&c, '}')) {
        for (;;) {
            if (!bcq_j_str_buf(&c, &kbuf, &kcap, &klen) || !bcq_j_eat(&c, ':')) {
                free(kbuf); free(fbuf); bcq_st_close(st, false); return false;
            }
            if (strcmp(kbuf, "__metadata__") == 0) {
                if (!bcq_j_skip(&c)) { free(kbuf); free(fbuf); bcq_st_close(st, false); return false; }
            } else {
                bcq_st_entry e;
                memset(&e, 0, sizeof(e));
                e.name = xmalloc(klen + 1);
                memcpy(e.name, kbuf, klen + 1);
                if (!bcq_j_eat(&c, '{')) { free(e.name); free(kbuf); free(fbuf); bcq_st_close(st, false); return false; }
                if (!bcq_j_eat(&c, '}')) {
                    for (;;) {
                        if (!bcq_j_str_buf(&c, &fbuf, &fcap, &flen) || !bcq_j_eat(&c, ':')) {
                            free(e.name); free(kbuf); free(fbuf); bcq_st_close(st, false); return false;
                        }
                        if (strcmp(fbuf, "dtype") == 0) {
                            if (!bcq_j_str_fixed(&c, e.dtype, sizeof(e.dtype))) {
                                free(e.name); free(kbuf); free(fbuf); bcq_st_close(st, false); return false;
                            }
                        } else if (strcmp(fbuf, "shape") == 0) {
                            if (!bcq_j_eat(&c, '[')) { free(e.name); free(kbuf); free(fbuf); bcq_st_close(st, false); return false; }
                            if (!bcq_j_eat(&c, ']')) {
                                for (;;) {
                                    int64_t dv = 0;
                                    if (!bcq_j_i64(&c, &dv)) { free(e.name); free(kbuf); free(fbuf); bcq_st_close(st, false); return false; }
                                    if (e.ndim < 4) e.shape[e.ndim++] = (uint64_t)dv;
                                    if (bcq_j_eat(&c, ',')) continue;
                                    if (!bcq_j_eat(&c, ']')) { free(e.name); free(kbuf); free(fbuf); bcq_st_close(st, false); return false; }
                                    break;
                                }
                            }
                        } else if (strcmp(fbuf, "data_offsets") == 0) {
                            int64_t s0 = 0, s1 = 0;
                            if (!bcq_j_eat(&c, '[') || !bcq_j_i64(&c, &s0) || !bcq_j_eat(&c, ',') ||
                                !bcq_j_i64(&c, &s1) || !bcq_j_eat(&c, ']')) {
                                free(e.name); free(kbuf); free(fbuf); bcq_st_close(st, false); return false;
                            }
                            e.off_start = (uint64_t)s0;
                            e.off_end = (uint64_t)s1;
                        } else {
                            if (!bcq_j_skip(&c)) { free(e.name); free(kbuf); free(fbuf); bcq_st_close(st, false); return false; }
                        }
                        if (bcq_j_eat(&c, ',')) continue;
                        if (!bcq_j_eat(&c, '}')) { free(e.name); free(kbuf); free(fbuf); bcq_st_close(st, false); return false; }
                        break;
                    }
                }
                if (st->data_base + e.off_end > st->file_size || e.off_end < e.off_start) {
                    free(e.name); free(kbuf); free(fbuf); bcq_st_close(st, false); return false;
                }
                if (st->n_entries == st->cap) {
                    st->cap = st->cap ? st->cap * 2u : 64u;
                    st->entries = xrealloc(st->entries, (size_t)st->cap * sizeof(*st->entries));
                }
                st->entries[st->n_entries++] = e;
            }
            if (bcq_j_eat(&c, ',')) continue;
            if (!bcq_j_eat(&c, '}')) { free(kbuf); free(fbuf); bcq_st_close(st, false); return false; }
            break;
        }
    }
    free(kbuf);
    free(fbuf);
    return true;
}

static const bcq_st_entry *bcq_st_find(const bcq_st_file *st, const char *name) {
    for (uint32_t i = 0; i < st->n_entries; i++) {
        if (strcmp(st->entries[i].name, name) == 0) return &st->entries[i];
    }
    return NULL;
}

static const uint8_t *bcq_st_ptr(const bcq_st_file *st, const bcq_st_entry *e, uint64_t *bytes) {
    if (bytes) *bytes = e->off_end - e->off_start;
    return st->map + st->data_base + e->off_start;
}

/* ---- String pool for HF tokenizer ---- */
typedef struct {
    char *data;
    size_t used;
    size_t cap;
} bcq_str_pool;

static const char *bcq_pool_add(bcq_str_pool *p, const char *s, size_t len) {
    if (p->used + len + 1 > p->cap) {
        size_t ncap = p->cap ? p->cap * 2 : (4u << 20);
        while (p->used + len + 1 > ncap) ncap *= 2;
        /* NOTE: caller must not hold raw pointers before pool freezes; we store offsets instead. */
        p->data = xrealloc(p->data, ncap);
        p->cap = ncap;
    }
    char *dst = p->data + p->used;
    memcpy(dst, s, len);
    dst[len] = '\0';
    p->used += len + 1;
    return dst;
}

typedef struct {
    size_t off;
    uint64_t len;
    int id;
    bool special;
} bcq_tok_tmp;

/* Load HuggingFace tokenizer.json into p36_vocab. */
static bool p36_bcq_vocab_load(p36_vocab *vocab, const char *dir, int eos_id_hint) {
    memset(vocab, 0, sizeof(*vocab));
    size_t dlen = strlen(dir);
    char *path = xmalloc(dlen + 32);
    snprintf(path, dlen + 32, "%s/tokenizer.json", dir);
    size_t jlen = 0;
    char *jtxt = bcq_read_file(path, &jlen);
    free(path);
    if (!jtxt) {
        fprintf(stderr, "p36: BCQ: missing %s/tokenizer.json\n", dir);
        return false;
    }

    bcq_str_pool pool = {0};
    pool.cap = 16u << 20;
    pool.data = xmalloc(pool.cap);

    bcq_tok_tmp *toks = NULL;
    size_t n_toks = 0, cap_toks = 0;
    bcq_tok_tmp *merges = NULL;
    size_t n_merges = 0, cap_merges = 0;
    int max_id = -1;

    bcq_jcur c = { jtxt, jtxt + jlen };
    char *kbuf = NULL, *sbuf = NULL, *sbuf2 = NULL;
    size_t kcap = 0, klen = 0, scap = 0, slen = 0, s2cap = 0, s2len = 0;
    bool ok = bcq_j_eat(&c, '{');
    if (ok && !bcq_j_eat(&c, '}')) {
        for (;;) {
            if (!bcq_j_str_buf(&c, &kbuf, &kcap, &klen) || !bcq_j_eat(&c, ':')) { ok = false; break; }
            if (strcmp(kbuf, "added_tokens") == 0) {
                if (!bcq_j_eat(&c, '[')) { ok = false; break; }
                if (!bcq_j_eat(&c, ']')) {
                    for (;;) {
                        int64_t tid = -1;
                        bool is_spec = false;
                        size_t clen = 0;
                        if (!bcq_j_eat(&c, '{')) { ok = false; break; }
                        if (!bcq_j_eat(&c, '}')) {
                            for (;;) {
                                if (!bcq_j_str_buf(&c, &sbuf2, &s2cap, &s2len) || !bcq_j_eat(&c, ':')) { ok = false; break; }
                                if (strcmp(sbuf2, "id") == 0) {
                                    if (!bcq_j_i64(&c, &tid)) { ok = false; break; }
                                } else if (strcmp(sbuf2, "content") == 0) {
                                    if (!bcq_j_str_buf(&c, &sbuf, &scap, &clen)) { ok = false; break; }
                                } else if (strcmp(sbuf2, "special") == 0) {
                                    if (!bcq_j_bool(&c, &is_spec)) { ok = false; break; }
                                } else {
                                    if (!bcq_j_skip(&c)) { ok = false; break; }
                                }
                                if (bcq_j_eat(&c, ',')) continue;
                                if (!bcq_j_eat(&c, '}')) ok = false;
                                break;
                            }
                        }
                        if (!ok) break;
                        if (tid >= 0 && sbuf) {
                            size_t off = pool.used;
                            (void)bcq_pool_add(&pool, sbuf, clen);
                            if (n_toks == cap_toks) {
                                cap_toks = cap_toks ? cap_toks * 2 : 1024;
                                toks = xrealloc(toks, cap_toks * sizeof(*toks));
                            }
                            toks[n_toks++] = (bcq_tok_tmp){ off, clen, (int)tid, true };
                            if ((int)tid > max_id) max_id = (int)tid;
                        }
                        if (bcq_j_eat(&c, ',')) continue;
                        if (!bcq_j_eat(&c, ']')) ok = false;
                        break;
                    }
                }
            } else if (strcmp(kbuf, "model") == 0) {
                if (!bcq_j_eat(&c, '{')) { ok = false; break; }
                if (!bcq_j_eat(&c, '}')) {
                    for (;;) {
                        if (!bcq_j_str_buf(&c, &sbuf2, &s2cap, &s2len) || !bcq_j_eat(&c, ':')) { ok = false; break; }
                        if (strcmp(sbuf2, "vocab") == 0) {
                            if (!bcq_j_eat(&c, '{')) { ok = false; break; }
                            if (!bcq_j_eat(&c, '}')) {
                                for (;;) {
                                    int64_t tid = -1;
                                    if (!bcq_j_str_buf(&c, &sbuf, &scap, &slen) || !bcq_j_eat(&c, ':') ||
                                        !bcq_j_i64(&c, &tid)) { ok = false; break; }
                                    size_t off = pool.used;
                                    (void)bcq_pool_add(&pool, sbuf, slen);
                                    if (n_toks == cap_toks) {
                                        cap_toks = cap_toks ? cap_toks * 2 : 262144;
                                        toks = xrealloc(toks, cap_toks * sizeof(*toks));
                                    }
                                    toks[n_toks++] = (bcq_tok_tmp){ off, slen, (int)tid, false };
                                    if ((int)tid > max_id) max_id = (int)tid;
                                    if (bcq_j_eat(&c, ',')) continue;
                                    if (!bcq_j_eat(&c, '}')) ok = false;
                                    break;
                                }
                            }
                        } else if (strcmp(sbuf2, "merges") == 0) {
                            if (!bcq_j_eat(&c, '[')) { ok = false; break; }
                            if (!bcq_j_eat(&c, ']')) {
                                for (;;) {
                                    bcq_j_ws(&c);
                                    size_t off = pool.used;
                                    size_t mlen = 0;
                                    if (c.p < c.end && *c.p == '"') {
                                        if (!bcq_j_str_buf(&c, &sbuf, &scap, &mlen)) { ok = false; break; }
                                        (void)bcq_pool_add(&pool, sbuf, mlen);
                                    } else if (c.p < c.end && *c.p == '[') {
                                        /* Newer tokenizers format: ["a", "b"] -> "a b" */
                                        size_t al = 0, bl = 0;
                                        if (!bcq_j_eat(&c, '[') || !bcq_j_str_buf(&c, &sbuf, &scap, &al) ||
                                            !bcq_j_eat(&c, ',') || !bcq_j_str_buf(&c, &sbuf2, &s2cap, &bl) ||
                                            !bcq_j_eat(&c, ']')) { ok = false; break; }
                                        mlen = al + 1 + bl;
                                        char *joined = xmalloc(mlen + 1);
                                        memcpy(joined, sbuf, al);
                                        joined[al] = ' ';
                                        memcpy(joined + al + 1, sbuf2, bl);
                                        joined[mlen] = '\0';
                                        (void)bcq_pool_add(&pool, joined, mlen);
                                        free(joined);
                                    } else {
                                        ok = false; break;
                                    }
                                    if (n_merges == cap_merges) {
                                        cap_merges = cap_merges ? cap_merges * 2 : 262144;
                                        merges = xrealloc(merges, cap_merges * sizeof(*merges));
                                    }
                                    merges[n_merges++] = (bcq_tok_tmp){ off, mlen, (int)(n_merges - 1), false };
                                    if (bcq_j_eat(&c, ',')) continue;
                                    if (!bcq_j_eat(&c, ']')) ok = false;
                                    break;
                                }
                            }
                        } else {
                            if (!bcq_j_skip(&c)) { ok = false; break; }
                        }
                        if (!ok) break;
                        if (bcq_j_eat(&c, ',')) continue;
                        if (!bcq_j_eat(&c, '}')) ok = false;
                        break;
                    }
                }
            } else {
                if (!bcq_j_skip(&c)) { ok = false; break; }
            }
            if (!ok) break;
            if (bcq_j_eat(&c, ',')) continue;
            if (!bcq_j_eat(&c, '}')) ok = false;
            break;
        }
    }
    free(kbuf); free(sbuf); free(sbuf2); free(jtxt);
    if (!ok || max_id < 0 || n_toks == 0) {
        free(toks); free(merges); free(pool.data);
        fprintf(stderr, "p36: BCQ: failed to parse %s/tokenizer.json\n", dir);
        return false;
    }

    /* Pad vocab size to model n_vocab (248320) or max_id + 1 */
    int n_vocab = (int)P36_N_VOCAB;
    if (max_id + 1 > n_vocab) n_vocab = max_id + 1;
    vocab->n_vocab = n_vocab;
    vocab->token = xcalloc((size_t)n_vocab, sizeof(vocab->token[0]));
    vocab->bcq_str_pool = pool.data;
    vocab->qwen_split = true;
    table_init(&vocab->token_to_id, (uint64_t)n_vocab);
    int special_cap = 0;

    /* Fill vocab->token and token_to_id (pool is now frozen, so pointers are stable). */
    for (size_t i = 0; i < n_toks; i++) {
        int id = toks[i].id;
        if (id < 0 || id >= n_vocab) continue;
        p36_str s = { pool.data + toks[i].off, toks[i].len };
        vocab->token[id] = s;
        table_put(&vocab->token_to_id, s, id);
        if (toks[i].special) {
            if (vocab->n_special == special_cap) {
                special_cap = special_cap ? special_cap * 2 : 64;
                vocab->special = xrealloc(vocab->special, (size_t)special_cap * sizeof(vocab->special[0]));
            }
            vocab->special[vocab->n_special++] = (p36_special_token){ .text = s, .id = id };
        }
    }
    for (int i = 0; i < n_vocab; i++) {
        if (!vocab->token[i].ptr) vocab->token[i] = (p36_str){ "", 0 };
    }
    table_init(&vocab->merge_rank, (uint64_t)n_merges);
    for (size_t i = 0; i < n_merges; i++) {
        p36_str ms = { pool.data + merges[i].off, merges[i].len };
        table_put(&vocab->merge_rank, ms, (int)i);
    }
    free(toks);
    free(merges);

    vocab->bos_id = -1;
    vocab->add_bos = false;
    vocab->im_start_id     = vocab_lookup_opt(vocab, "<|im_start|>");
    vocab->im_end_id       = vocab_lookup_opt(vocab, "<|im_end|>");
    vocab->think_start_id  = vocab_lookup_opt(vocab, "<think>");
    vocab->think_end_id    = vocab_lookup_opt(vocab, "</think>");
    vocab->text_start_id   = -1;
    vocab->vision_start_id = vocab_lookup_opt(vocab, "<|vision_start|>");
    vocab->vision_end_id   = vocab_lookup_opt(vocab, "<|vision_end|>");
    vocab->image_pad_id    = vocab_lookup_opt(vocab, "<|image_pad|>");
    vocab->video_pad_id    = vocab_lookup_opt(vocab, "<|video_pad|>");
    vocab->eos_id          = eos_id_hint >= 0 ? eos_id_hint
                           : (vocab->im_end_id >= 0 ? vocab->im_end_id : vocab_lookup_opt(vocab, "<|endoftext|>"));
    return true;
}

/* ---- BCQ manifest parsing structures ---- */
typedef struct {
    char name[128];
    char file[64];
    char key[160];
    char codec[16];
    char dtype[16];
    char signs_key[64];
    uint32_t codec_id;
    uint32_t hi_off_w;
    uint32_t sc_off_w;
    uint32_t lpr;
    uint64_t nbytes;
    uint64_t shape[4];
    uint32_t ndim;
    bool rotate;
    bool host_only;
} bcq_tmeta;

typedef struct {
    uint32_t layer;
    char experts_file[64];
    char gu_signs_key[64];
    char dn_signs_key[64];
    bool gu_rot;
    bool dn_rot;
    uint64_t blob_bytes;
} bcq_lmeta;

typedef struct {
    int64_t format_version;
    char arch[64];
    char layout[32];
    int64_t scale_group_size;
    int64_t rot_block_size;
    uint32_t n_layers;

    double nf4[16];
    double cb_gu_pv2[16][2];
    double cb_gu_pv25[32][2];
    double cb_dn_pv2[16][2];
    double cb_dn_pv25[32][2];
    bool has_cb;

    bool has_ple;
    char ple_file[64];
    char ple_codec[16];
    uint64_t ple_rows;
    uint32_t ple_dim;
    uint32_t ple_row_bytes;
    uint64_t ple_size_bytes;

    bool has_fh;
    uint32_t fh_n_clusters;
    uint32_t fh_cluster_size;
    char fh_centroids_key[64];
    char fh_perm_key[64];

    bcq_tmeta *tensors;
    uint32_t n_tensors;
    uint32_t cap_tensors;

    bcq_lmeta layers[P36_MAX_LAYER];
    uint32_t n_layer_entries;
} bcq_manifest;

static bool bcq_parse_f64_1d(bcq_jcur *c, double *out, uint32_t n) {
    if (!bcq_j_eat(c, '[')) return false;
    for (uint32_t i = 0; i < n; i++) {
        if (i && !bcq_j_eat(c, ',')) return false;
        if (!bcq_j_f64(c, &out[i])) return false;
    }
    return bcq_j_eat(c, ']');
}

static bool bcq_parse_f64_2d(bcq_jcur *c, double out[][2], uint32_t n) {
    if (!bcq_j_eat(c, '[')) return false;
    for (uint32_t i = 0; i < n; i++) {
        if (i && !bcq_j_eat(c, ',')) return false;
        if (!bcq_j_eat(c, '[') || !bcq_j_f64(c, &out[i][0]) ||
            !bcq_j_eat(c, ',') || !bcq_j_f64(c, &out[i][1]) || !bcq_j_eat(c, ']'))
            return false;
    }
    return bcq_j_eat(c, ']');
}

static bool bcq_parse_manifest(bcq_manifest *mf, const char *dir) {
    memset(mf, 0, sizeof(*mf));
    size_t dlen = strlen(dir);
    char *path = xmalloc(dlen + 16);
    snprintf(path, dlen + 16, "%s/bcq.json", dir);
    size_t jlen = 0;
    char *jtxt = bcq_read_file(path, &jlen);
    free(path);
    if (!jtxt) return false;

    bcq_jcur c = { jtxt, jtxt + jlen };
    char *kbuf = NULL, *fbuf = NULL, *sbuf = NULL;
    size_t kcap = 0, klen = 0, fcap = 0, flen = 0, scap = 0, slen = 0;
    bool ok = bcq_j_eat(&c, '{');
    if (ok && !bcq_j_eat(&c, '}')) {
        for (;;) {
            if (!bcq_j_str_buf(&c, &kbuf, &kcap, &klen) || !bcq_j_eat(&c, ':')) { ok = false; break; }
            if (strcmp(kbuf, "format_version") == 0) {
                ok = bcq_j_i64(&c, &mf->format_version);
            } else if (strcmp(kbuf, "arch") == 0) {
                ok = bcq_j_str_fixed(&c, mf->arch, sizeof(mf->arch));
            } else if (strcmp(kbuf, "layout") == 0) {
                ok = bcq_j_str_fixed(&c, mf->layout, sizeof(mf->layout));
            } else if (strcmp(kbuf, "scale_group_size") == 0) {
                ok = bcq_j_i64(&c, &mf->scale_group_size);
            } else if (strcmp(kbuf, "rot_block_size") == 0) {
                ok = bcq_j_i64(&c, &mf->rot_block_size);
            } else if (strcmp(kbuf, "n_layers") == 0) {
                int64_t v = 0; ok = bcq_j_i64(&c, &v); mf->n_layers = (uint32_t)v;
            } else if (strcmp(kbuf, "codebooks") == 0) {
                ok = bcq_j_eat(&c, '{');
                if (ok && !bcq_j_eat(&c, '}')) {
                    for (;;) {
                        if (!bcq_j_str_buf(&c, &fbuf, &fcap, &flen) || !bcq_j_eat(&c, ':')) { ok = false; break; }
                        if (strcmp(fbuf, "nf4") == 0) ok = bcq_parse_f64_1d(&c, mf->nf4, 16);
                        else if (strcmp(fbuf, "cb_gate_up_pv2") == 0) ok = bcq_parse_f64_2d(&c, mf->cb_gu_pv2, 16);
                        else if (strcmp(fbuf, "cb_gate_up_pv25") == 0) ok = bcq_parse_f64_2d(&c, mf->cb_gu_pv25, 32);
                        else if (strcmp(fbuf, "cb_down_pv2") == 0) ok = bcq_parse_f64_2d(&c, mf->cb_dn_pv2, 16);
                        else if (strcmp(fbuf, "cb_down_pv25") == 0) ok = bcq_parse_f64_2d(&c, mf->cb_dn_pv25, 32);
                        else ok = bcq_j_skip(&c);
                        if (!ok) break;
                        if (bcq_j_eat(&c, ',')) continue;
                        ok = bcq_j_eat(&c, '}');
                        break;
                    }
                }
                mf->has_cb = ok;
            } else if (strcmp(kbuf, "ple_ngram") == 0) {
                if (bcq_j_null(&c)) {
                    mf->has_ple = false;
                } else {
                    ok = bcq_j_eat(&c, '{');
                    if (ok && !bcq_j_eat(&c, '}')) {
                        for (;;) {
                            if (!bcq_j_str_buf(&c, &fbuf, &fcap, &flen) || !bcq_j_eat(&c, ':')) { ok = false; break; }
                            int64_t iv = 0;
                            if (strcmp(fbuf, "file") == 0) ok = bcq_j_str_fixed(&c, mf->ple_file, sizeof(mf->ple_file));
                            else if (strcmp(fbuf, "codec") == 0) ok = bcq_j_str_fixed(&c, mf->ple_codec, sizeof(mf->ple_codec));
                            else if (strcmp(fbuf, "rows") == 0) { ok = bcq_j_i64(&c, &iv); mf->ple_rows = (uint64_t)iv; }
                            else if (strcmp(fbuf, "dim") == 0) { ok = bcq_j_i64(&c, &iv); mf->ple_dim = (uint32_t)iv; }
                            else if (strcmp(fbuf, "row_bytes") == 0) { ok = bcq_j_i64(&c, &iv); mf->ple_row_bytes = (uint32_t)iv; }
                            else if (strcmp(fbuf, "size_bytes") == 0) { ok = bcq_j_i64(&c, &iv); mf->ple_size_bytes = (uint64_t)iv; }
                            else ok = bcq_j_skip(&c);
                            if (!ok) break;
                            if (bcq_j_eat(&c, ',')) continue;
                            ok = bcq_j_eat(&c, '}');
                            break;
                        }
                    }
                    mf->has_ple = ok && mf->ple_file[0] != '\0';
                }
            } else if (strcmp(kbuf, "flashhead") == 0) {
                if (bcq_j_null(&c)) {
                    mf->has_fh = false;
                } else {
                    ok = bcq_j_eat(&c, '{');
                    if (ok && !bcq_j_eat(&c, '}')) {
                        for (;;) {
                            if (!bcq_j_str_buf(&c, &fbuf, &fcap, &flen) || !bcq_j_eat(&c, ':')) { ok = false; break; }
                            int64_t iv = 0;
                            if (strcmp(fbuf, "n_clusters") == 0) { ok = bcq_j_i64(&c, &iv); mf->fh_n_clusters = (uint32_t)iv; }
                            else if (strcmp(fbuf, "cluster_size") == 0) { ok = bcq_j_i64(&c, &iv); mf->fh_cluster_size = (uint32_t)iv; }
                            else if (strcmp(fbuf, "centroids_key") == 0) ok = bcq_j_str_fixed(&c, mf->fh_centroids_key, sizeof(mf->fh_centroids_key));
                            else if (strcmp(fbuf, "perm_key") == 0) ok = bcq_j_str_fixed(&c, mf->fh_perm_key, sizeof(mf->fh_perm_key));
                            else ok = bcq_j_skip(&c);
                            if (!ok) break;
                            if (bcq_j_eat(&c, ',')) continue;
                            ok = bcq_j_eat(&c, '}');
                            break;
                        }
                    }
                    mf->has_fh = ok && mf->fh_n_clusters > 0 && mf->fh_cluster_size > 0 &&
                                 mf->fh_centroids_key[0] != '\0' && mf->fh_perm_key[0] != '\0';
                }
            } else if (strcmp(kbuf, "tensors") == 0) {
                ok = bcq_j_eat(&c, '{');
                if (ok && !bcq_j_eat(&c, '}')) {
                    for (;;) {
                        bcq_tmeta tm;
                        memset(&tm, 0, sizeof(tm));
                        if (!bcq_j_str_buf(&c, &sbuf, &scap, &slen) || !bcq_j_eat(&c, ':') || !bcq_j_eat(&c, '{')) {
                            ok = false; break;
                        }
                        if (slen >= sizeof(tm.name)) { ok = false; break; }
                        memcpy(tm.name, sbuf, slen + 1);
                        if (!bcq_j_eat(&c, '}')) {
                            for (;;) {
                                if (!bcq_j_str_buf(&c, &fbuf, &fcap, &flen) || !bcq_j_eat(&c, ':')) { ok = false; break; }
                                int64_t iv = 0;
                                if (strcmp(fbuf, "file") == 0) ok = bcq_j_str_fixed(&c, tm.file, sizeof(tm.file));
                                else if (strcmp(fbuf, "key") == 0) ok = bcq_j_str_fixed(&c, tm.key, sizeof(tm.key));
                                else if (strcmp(fbuf, "codec") == 0) ok = bcq_j_str_fixed(&c, tm.codec, sizeof(tm.codec));
                                else if (strcmp(fbuf, "dtype") == 0) ok = bcq_j_str_fixed(&c, tm.dtype, sizeof(tm.dtype));
                                else if (strcmp(fbuf, "signs_key") == 0) {
                                    if (!bcq_j_null(&c)) ok = bcq_j_str_fixed(&c, tm.signs_key, sizeof(tm.signs_key));
                                } else if (strcmp(fbuf, "codec_id") == 0) { ok = bcq_j_i64(&c, &iv); tm.codec_id = (uint32_t)iv; }
                                else if (strcmp(fbuf, "hi_off_words") == 0) { ok = bcq_j_i64(&c, &iv); tm.hi_off_w = (uint32_t)iv; }
                                else if (strcmp(fbuf, "sc_off_words") == 0) { ok = bcq_j_i64(&c, &iv); tm.sc_off_w = (uint32_t)iv; }
                                else if (strcmp(fbuf, "lpr") == 0) { ok = bcq_j_i64(&c, &iv); tm.lpr = (uint32_t)iv; }
                                else if (strcmp(fbuf, "nbytes") == 0) { ok = bcq_j_i64(&c, &iv); tm.nbytes = (uint64_t)iv; }
                                else if (strcmp(fbuf, "rotate") == 0) ok = bcq_j_bool(&c, &tm.rotate);
                                else if (strcmp(fbuf, "host_only") == 0) ok = bcq_j_bool(&c, &tm.host_only);
                                else if (strcmp(fbuf, "shape") == 0) {
                                    ok = bcq_j_eat(&c, '[');
                                    if (ok && !bcq_j_eat(&c, ']')) {
                                        for (;;) {
                                            if (!bcq_j_i64(&c, &iv)) { ok = false; break; }
                                            if (tm.ndim < 4) tm.shape[tm.ndim++] = (uint64_t)iv;
                                            if (bcq_j_eat(&c, ',')) continue;
                                            ok = bcq_j_eat(&c, ']');
                                            break;
                                        }
                                    }
                                } else ok = bcq_j_skip(&c);
                                if (!ok) break;
                                if (bcq_j_eat(&c, ',')) continue;
                                ok = bcq_j_eat(&c, '}');
                                break;
                            }
                        }
                        if (!ok) break;
                        if (mf->n_tensors == mf->cap_tensors) {
                            mf->cap_tensors = mf->cap_tensors ? mf->cap_tensors * 2u : 1024u;
                            mf->tensors = xrealloc(mf->tensors, (size_t)mf->cap_tensors * sizeof(*mf->tensors));
                        }
                        mf->tensors[mf->n_tensors++] = tm;
                        if (bcq_j_eat(&c, ',')) continue;
                        ok = bcq_j_eat(&c, '}');
                        break;
                    }
                }
            } else if (strcmp(kbuf, "layers") == 0) {
                ok = bcq_j_eat(&c, '[');
                if (ok && !bcq_j_eat(&c, ']')) {
                    for (;;) {
                        bcq_lmeta lm;
                        memset(&lm, 0, sizeof(lm));
                        if (!bcq_j_eat(&c, '{')) { ok = false; break; }
                        if (!bcq_j_eat(&c, '}')) {
                            for (;;) {
                                if (!bcq_j_str_buf(&c, &fbuf, &fcap, &flen) || !bcq_j_eat(&c, ':')) { ok = false; break; }
                                int64_t iv = 0;
                                if (strcmp(fbuf, "layer") == 0) { ok = bcq_j_i64(&c, &iv); lm.layer = (uint32_t)iv; }
                                else if (strcmp(fbuf, "experts_file") == 0) ok = bcq_j_str_fixed(&c, lm.experts_file, sizeof(lm.experts_file));
                                else if (strcmp(fbuf, "blob_bytes") == 0) { ok = bcq_j_i64(&c, &iv); lm.blob_bytes = (uint64_t)iv; }
                                else if (strcmp(fbuf, "gate_up") == 0 || strcmp(fbuf, "down") == 0) {
                                    bool is_gu = (fbuf[0] == 'g');
                                    ok = bcq_j_eat(&c, '{');
                                    if (ok && !bcq_j_eat(&c, '}')) {
                                        for (;;) {
                                            if (!bcq_j_str_buf(&c, &sbuf, &scap, &slen) || !bcq_j_eat(&c, ':')) { ok = false; break; }
                                            if (strcmp(sbuf, "rotate") == 0) ok = bcq_j_bool(&c, is_gu ? &lm.gu_rot : &lm.dn_rot);
                                            else if (strcmp(sbuf, "signs_key") == 0) {
                                                if (!bcq_j_null(&c)) ok = bcq_j_str_fixed(&c, is_gu ? lm.gu_signs_key : lm.dn_signs_key, 64);
                                            } else ok = bcq_j_skip(&c);
                                            if (!ok) break;
                                            if (bcq_j_eat(&c, ',')) continue;
                                            ok = bcq_j_eat(&c, '}');
                                            break;
                                        }
                                    }
                                } else ok = bcq_j_skip(&c);
                                if (!ok) break;
                                if (bcq_j_eat(&c, ',')) continue;
                                ok = bcq_j_eat(&c, '}');
                                break;
                            }
                        }
                        if (!ok) break;
                        if (lm.layer < P36_MAX_LAYER) {
                            mf->layers[lm.layer] = lm;
                            mf->n_layer_entries++;
                        }
                        if (bcq_j_eat(&c, ',')) continue;
                        ok = bcq_j_eat(&c, ']');
                        break;
                    }
                }
            } else {
                ok = bcq_j_skip(&c);
            }
            if (!ok) break;
            if (bcq_j_eat(&c, ',')) continue;
            ok = bcq_j_eat(&c, '}');
            break;
        }
    }
    free(kbuf); free(fbuf); free(sbuf); free(jtxt);
    return ok;
}

static const bcq_tmeta *bcq_mf_find(const bcq_manifest *mf, const char *name) {
    for (uint32_t i = 0; i < mf->n_tensors; i++) {
        if (strcmp(mf->tensors[i].name, name) == 0) return &mf->tensors[i];
    }
    return NULL;
}

typedef struct {
    char key[64];
    uint32_t word_off;
} bcq_sign_entry;

static uint32_t bcq_find_signs_off(const bcq_sign_entry *tab, uint32_t n, const char *key, bool required) {
    if (!key || !key[0]) {
        if (required) p36_die("BCQ: missing required signs_key");
        return 0;
    }
    for (uint32_t i = 0; i < n; i++) {
        if (strcmp(tab[i].key, key) == 0) return tab[i].word_off;
    }
    fprintf(stderr, "p36: BCQ: sign mask not found in trunk.safetensors: %s\n", key);
    exit(1);
}

static uint32_t bcq_codec_to_p36_type(uint32_t cid) {
    if (cid == 6u) return P36_TENSOR_BCQ_NF4B;
    if (cid == 7u) return P36_TENSOR_BCQ_Q6R;
    if (cid == 8u) return P36_TENSOR_BCQ_Q8R;
    fprintf(stderr, "p36: BCQ: unknown/unsupported dense codec_id %u\n", cid);
    exit(1);
}

typedef struct {
    uint8_t *buf;
    uint64_t used;
    uint64_t cap;
    p36_tensor *tensors;
    uint32_t n_tensors;
    uint32_t cap_tensors;
} bcq_raw_builder;

static p36_tensor *bcq_add_tensor_slot(bcq_raw_builder *rb, const char *name, uint32_t type,
                                       uint32_t ndim, uint64_t d0, uint64_t d1,
                                       uint64_t abs_off, uint64_t bytes, int32_t bcq_id,
                                       bool in_head_map) {
    if (rb->n_tensors >= rb->cap_tensors) p36_die("BCQ: tensor table overflow");
    p36_tensor *t = &rb->tensors[rb->n_tensors++];
    memset(t, 0, sizeof(*t));
    size_t nlen = strlen(name);
    char *nc = xmalloc(nlen + 1);
    memcpy(nc, name, nlen + 1);
    t->name = (p36_str){ nc, nlen };
    t->ndim = ndim;
    t->dim[0] = d0;
    t->dim[1] = d1;
    t->type = type;
    t->rel_offset = abs_off;
    t->abs_offset = abs_off;
    t->elements = ndim == 1 ? d0 : d0 * d1;
    t->bytes = bytes;
    t->bcq_id = bcq_id;
    t->in_head_map = in_head_map;
    return t;
}

static p36_tensor *bcq_copy_raw_tensor(bcq_raw_builder *rb, const bcq_st_file *st,
                                       const bcq_manifest *mf, const char *hf_name,
                                       uint32_t expected_type, uint32_t ndim,
                                       uint64_t d0, uint64_t d1, int transform) {
    /* transform: 0=copy, 1=A_log -> -exp(A_log), 2=F32 -> BF16 */
    const bcq_tmeta *tm = bcq_mf_find(mf, hf_name);
    if (!tm) { fprintf(stderr, "p36: BCQ: missing tensor %s in bcq.json\n", hf_name); exit(1); }
    const bcq_st_entry *se = bcq_st_find(st, tm->key);
    if (!se) { fprintf(stderr, "p36: BCQ: missing key %s in safetensors\n", tm->key); exit(1); }
    uint64_t src_bytes = 0;
    const uint8_t *src = bcq_st_ptr(st, se, &src_bytes);
    uint64_t dst_bytes = (transform == 2) ? (src_bytes / 2u) : src_bytes;
    uint64_t off = (rb->used + 255ull) & ~255ull;
    if (off + dst_bytes > rb->cap) p36_die("BCQ: raw arena overflow");
    if (transform == 0) {
        memcpy(rb->buf + off, src, (size_t)dst_bytes);
    } else if (transform == 1) {
        const float *sf = (const float *)src;
        float *df = (float *)(rb->buf + off);
        uint64_t n = src_bytes / sizeof(float);
        for (uint64_t i = 0; i < n; i++) df[i] = -expf(sf[i]);
    } else if (transform == 2) {
        const float *sf = (const float *)src;
        uint16_t *db = (uint16_t *)(rb->buf + off);
        uint64_t n = src_bytes / sizeof(float);
        for (uint64_t i = 0; i < n; i++) db[i] = p36_f32_to_bf16_rne(sf[i]);
    }
    rb->used = off + dst_bytes;
    return bcq_add_tensor_slot(rb, hf_name, expected_type, ndim, d0, d1, off, dst_bytes, -1, false);
}

#ifndef P36_NO_GPU
static p36_tensor *bcq_upload_dense_tensor(bcq_raw_builder *rb, const bcq_st_file *st,
                                           const bcq_manifest *mf, const char *hf_name,
                                           const bcq_sign_entry *signs, uint32_t n_signs,
                                           uint64_t exp_in, uint64_t exp_out) {
    const bcq_tmeta *tm = bcq_mf_find(mf, hf_name);
    if (!tm) { fprintf(stderr, "p36: BCQ: missing dense tensor %s in bcq.json\n", hf_name); exit(1); }
    uint32_t p36_type = bcq_codec_to_p36_type(tm->codec_id);
    if (tm->ndim != 2 || tm->shape[0] != exp_out || tm->shape[1] != exp_in) {
        fprintf(stderr, "p36: BCQ: shape mismatch for %s: got [%" PRIu64 ", %" PRIu64 "], want [%" PRIu64 ", %" PRIu64 "]\n",
                hf_name, tm->shape[0], tm->shape[1], exp_out, exp_in);
        exit(1);
    }
    const bcq_st_entry *se = bcq_st_find(st, tm->key);
    if (!se) { fprintf(stderr, "p36: BCQ: missing key %s in safetensors\n", tm->key); exit(1); }
    uint64_t nbytes = 0;
    const uint8_t *ptr = bcq_st_ptr(st, se, &nbytes);
    uint32_t soff = tm->rotate ? bcq_find_signs_off(signs, n_signs, tm->signs_key, true) : 0u;
    int32_t id = p36_gpu_bcq_register_dense(ptr, nbytes, tm->codec_id,
                                            (uint32_t)exp_out, (uint32_t)exp_in,
                                            tm->hi_off_w, tm->sc_off_w, tm->lpr, soff, tm->rotate);
    if (id < 0) {
        fprintf(stderr, "p36: BCQ: GPU upload failed for %s\n", hf_name);
        exit(1);
    }
    return bcq_add_tensor_slot(rb, hf_name, p36_type, 2, exp_in, exp_out, 0, nbytes, id, false);
}

static p36_tensor *bcq_upload_merged_hc_down_inject(bcq_raw_builder *rb, const bcq_st_file *st,
                                                    const bcq_manifest *mf,
                                                    const char *down_name, const char *inj_name) {
    const bcq_tmeta *td = bcq_mf_find(mf, down_name);
    const bcq_tmeta *ti = bcq_mf_find(mf, inj_name);
    if (!td || !ti) {
        fprintf(stderr, "p36: BCQ: missing HC tensors %s / %s\n", down_name, inj_name);
        exit(1);
    }
    if (td->codec_id != 8u || ti->codec_id != 8u || td->rotate || ti->rotate ||
        td->shape[0] != P36_Q4_HC_LOW_RANK || ti->shape[0] != P36_Q4_HC ||
        td->shape[1] != P36_Q4_HC * P36_N_EMBD || ti->shape[1] != P36_Q4_HC * P36_N_EMBD) {
        fprintf(stderr, "p36: BCQ: unexpected HC down/inject layout for %s\n", down_name);
        exit(1);
    }
    const bcq_st_entry *sd = bcq_st_find(st, td->key);
    const bcq_st_entry *si = bcq_st_find(st, ti->key);
    if (!sd || !si) p36_die("BCQ: missing HC down/inject keys in trunk.safetensors");
    uint64_t bd = 0, bi = 0;
    const uint8_t *pd = bcq_st_ptr(st, sd, &bd);
    const uint8_t *pi = bcq_st_ptr(st, si, &bi);
    int32_t id = p36_gpu_bcq_register_dense_merged_q8r(
        pd, P36_Q4_HC_LOW_RANK, td->sc_off_w,
        pi, P36_Q4_HC, ti->sc_off_w,
        P36_Q4_HC * P36_N_EMBD);
    if (id < 0) p36_die("BCQ: GPU merged HC upload failed");
    return bcq_add_tensor_slot(rb, down_name, P36_TENSOR_BCQ_Q8R, 2,
                               P36_Q4_HC * P36_N_EMBD, P36_Q4_HC_LOW_RANK + P36_Q4_HC,
                               0, bd + bi, id, false);
}

/* Direct-key helpers for self-contained mtp.safetensors (unrotated q8r / raw F32 / raw F16) */
static p36_tensor *bcq_mtp_copy_f32(bcq_raw_builder *rb, const bcq_st_file *st,
                                    const char *key, uint64_t len) {
    const bcq_st_entry *se = bcq_st_find(st, key);
    if (!se) { fprintf(stderr, "p36: BCQ MTP: missing norm key %s\n", key); exit(1); }
    uint64_t nb = 0;
    const uint8_t *src = bcq_st_ptr(st, se, &nb);
    if (nb != len * sizeof(float)) {
        fprintf(stderr, "p36: BCQ MTP: bad size for %s: got %" PRIu64 ", want %" PRIu64 "\n",
                key, nb, len * sizeof(float));
        exit(1);
    }
    uint64_t off = (rb->used + 63u) & ~63ull;
    if (off + nb > rb->cap) {
        while (off + nb > rb->cap) rb->cap = rb->cap ? rb->cap * 2u : (8ull << 20);
        rb->buf = xrealloc(rb->buf, (size_t)rb->cap);
    }
    memcpy(rb->buf + off, src, (size_t)nb);
    rb->used = off + nb;
    return bcq_add_tensor_slot(rb, key, P36_TENSOR_F32, 1, len, 0, off, nb, -1, false);
}

static p36_tensor *bcq_mtp_upload_q8r(bcq_raw_builder *rb, const bcq_st_file *st,
                                      const char *key, uint64_t exp_in, uint64_t exp_out,
                                      uint64_t *gpu_bytes) {
    const bcq_st_entry *se = bcq_st_find(st, key);
    if (!se) { fprintf(stderr, "p36: BCQ MTP: missing dense key %s\n", key); exit(1); }
    uint64_t nb = 0;
    const uint8_t *ptr = bcq_st_ptr(st, se, &nb);
    uint32_t sc_off_w = (uint32_t)((exp_out * exp_in) >> 2u);
    int32_t id = p36_gpu_bcq_register_dense(ptr, nb, 8u, (uint32_t)exp_out, (uint32_t)exp_in,
                                            sc_off_w, sc_off_w, 1u, 0u, false);
    if (id < 0) { fprintf(stderr, "p36: BCQ MTP: GPU upload failed for %s\n", key); exit(1); }
    if (gpu_bytes) *gpu_bytes += nb;
    return bcq_add_tensor_slot(rb, key, P36_TENSOR_BCQ_Q8R, 2, exp_in, exp_out, 0, nb, id, false);
}

static p36_tensor *bcq_mtp_upload_merged_hc(bcq_raw_builder *rb, const bcq_st_file *st,
                                            const char *down_key, const char *inj_key,
                                            uint64_t *gpu_bytes) {
    const bcq_st_entry *sd = bcq_st_find(st, down_key);
    const bcq_st_entry *si = bcq_st_find(st, inj_key);
    if (!sd || !si) p36_die("BCQ MTP: missing HC down/inject keys");
    uint64_t bd = 0, bi = 0;
    const uint8_t *pd = bcq_st_ptr(st, sd, &bd);
    const uint8_t *pi = bcq_st_ptr(st, si, &bi);
    uint32_t K = P36_Q4_HC * P36_N_EMBD;
    int32_t id = p36_gpu_bcq_register_dense_merged_q8r(
        pd, P36_Q4_HC_LOW_RANK, (P36_Q4_HC_LOW_RANK * K) >> 2u,
        pi, P36_Q4_HC, (P36_Q4_HC * K) >> 2u, K);
    if (id < 0) p36_die("BCQ MTP: GPU merged HC upload failed");
    if (gpu_bytes) *gpu_bytes += bd + bi;
    return bcq_add_tensor_slot(rb, down_key, P36_TENSOR_BCQ_Q8R, 2,
                               K, P36_Q4_HC_LOW_RANK + P36_Q4_HC, 0, bd + bi, id, false);
}
#endif

static bool p36_bcq_engine_load(p36_engine *e, const p36_engine_options *opt) {
    const char *dir = opt->model_path;
    double t0 = p36_now_sec();
    bcq_manifest mf;
    if (!bcq_parse_manifest(&mf, dir)) {
        fprintf(stderr, "p36: BCQ: failed to parse %s/bcq.json\n", dir);
        return false;
    }
    if (mf.format_version != 1) {
        fprintf(stderr, "p36: BCQ: unsupported format_version %" PRId64 " (expected 1)\n", mf.format_version);
        free(mf.tensors);
        return false;
    }
    if (strcmp(mf.arch, "qwen4_moe") != 0) {
        fprintf(stderr, "p36: BCQ: unsupported arch '%s' (expected 'qwen4_moe')\n", mf.arch);
        free(mf.tensors);
        return false;
    }
    if (strcmp(mf.layout, "XCOAL") != 0 || mf.scale_group_size != 128 || mf.rot_block_size != 32) {
        fprintf(stderr, "p36: BCQ: unsupported layout=%s gs=%" PRId64 " rb=%" PRId64 "\n",
                mf.layout, mf.scale_group_size, mf.rot_block_size);
        free(mf.tensors);
        return false;
    }
    if (mf.n_layers != P36_SHAPE_QWEN4EXP.n_layer || !mf.has_cb) {
        fprintf(stderr, "p36: BCQ: invalid n_layers=%u or missing codebooks\n", mf.n_layers);
        free(mf.tensors);
        return false;
    }
static const uint32_t hr_plan[40]={1583153152,0,0,0,0,0,1530462208,0,0,0,0,0,1786314752,0,0,0,0,0,0,1635778560,0,0,0,0,0,0,1536688128,0,0,0,0,0,0,1548091392,0,0,0,0,0,0};

    const char *hr_opt = getenv("HR_BCQ_BANKS");
    unsigned hr_count = 0;
    if (hr_opt && strcmp(hr_opt, "0")) {
        const char *fit_opt = getenv("P36_BCQ_FIT");
        if ((strcmp(hr_opt,"12") && strcmp(hr_opt,"40")) ||
            !fit_opt || strcmp(fit_opt, "1") || opt->quality ||
            opt->mtp_draft_tokens != 5 || !p36_backend_uses_graph(opt->backend) ||
            getenv("P36_VK_SKIP_BARRIERS") || getenv("P36_MTP_SPEC_DISABLE")) {
            fprintf(stderr, "HR_BANK rejected configuration\n");
            free(mf.tensors);
            return false;
        }
        hr_count = (!strcmp(hr_opt,"12") ? 12u : 40u);
        static const uint64_t expected[40] = {306970624,295370752,302448640,286326784,295174144,282329088,279445504,277676032,286523392,288882688,286326784,287178752,290258944,289865728,295108608,284753920,280428544,280297472,281739264,276496384,265158656,263520256,254279680,264830976,258539520,253886464,249692160,249495552,252575744,252379136,243662848,241762304,243859456,242876416,241762304,251002880,242876416,251199488,254935040,251658240};
        uint64_t saved = 0;
        for (unsigned i = 0; i < hr_count; ++i) {
            if (mf.layers[i].blob_bytes != expected[i]) {
                fprintf(stderr, "HR_BANK rejected layer %u size\n", i);
                free(mf.tensors);
                return false;
            }
            saved += expected[i];
        }
        for (unsigned i=0;i<hr_count;++i) saved -= hr_plan[i];
        fprintf(stderr, "HR_COLD layers=%u group0=%llu planned_saved=%llu\n", hr_count,
                (unsigned long long)hr_plan[0], (unsigned long long)saved);
    }
static const uint32_t hr_arena[40]={1776074752,0,0,0,0,0,1713324032,0,0,0,0,0,2010284032,0,0,0,0,0,0,1849688064,0,0,0,0,0,0,1750597632,0,0,0,0,0,0,1743486976,0,0,0,0,0,0};

    /* Bank-free profiles: banks are all-or-nothing. HR_BCQ_BANKS=40 is the 128K
     * loan profile (fixed KV required); no banks = every expert resident,
     * KV owned by the runtime (bank-free profiles 32K/48K/64K). */
    if (hr_count == 0) {
        p36_hr_banked = false;
        fprintf(stderr,"HR_RESIDENT all experts resident, no loan\n");
    } else if (hr_count != 40 || !getenv("P36_BCQ_FIXED_KV") ||
        strcmp(getenv("P36_BCQ_FIXED_KV"), "1")) {
        free(mf.tensors);
        return false;
    } else {
        p36_hr_banked = true;
        fprintf(stderr,"HR_LOAN cut=%u drain=%u transition=%u extra=%u\n",
                4096,0,0,23396352);
    }
    /* Strict upfront codec validation for all dense tensors */
    for (uint32_t i = 0; i < mf.n_tensors; i++) {
        const bcq_tmeta *tm = &mf.tensors[i];
        if (strcmp(tm->codec, "raw") == 0 || strcmp(tm->codec, "bf16_u16") == 0) continue;
        if (tm->codec_id != 6u && tm->codec_id != 7u && tm->codec_id != 8u) {
            fprintf(stderr, "p36: BCQ: unknown dense codec '%s' (id=%u) on %s\n",
                    tm->codec, tm->codec_id, tm->name);
            free(mf.tensors);
            return false;
        }
    }

    g_p36_shape = P36_SHAPE_QWEN4EXP;
    e->variant = g_p36_shape.variant;
    e->model.is_bcq = true;
    e->model.fd = -1;
    e->model.bcq_head_fd = -1;
    e->model.bcq_dir = p36_strdup(dir);
    e->model.version = (uint32_t)mf.format_version;
    e->model.owned = true;
    {
        const char *base = strrchr(dir, '/');
        e->model.bcq_model_name = p36_strdup(base && base[1] ? base + 1 : dir);
    }

    /* Optional generation_config.json for sampling defaults & eos_token_id */
    int gen_eos_id = -1;
    {
        size_t dlen = strlen(dir);
        char *gpath = xmalloc(dlen + 32);
        snprintf(gpath, dlen + 32, "%s/generation_config.json", dir);
        size_t glen = 0;
        char *gtxt = bcq_read_file(gpath, &glen);
        free(gpath);
        if (gtxt) {
            bcq_jcur c = { gtxt, gtxt + glen };
            char *kbuf = NULL;
            size_t kcap = 0, klen = 0;
            if (bcq_j_eat(&c, '{') && !bcq_j_eat(&c, '}')) {
                for (;;) {
                    if (!bcq_j_str_buf(&c, &kbuf, &kcap, &klen) || !bcq_j_eat(&c, ':')) break;
                    if (strcmp(kbuf, "eos_token_id") == 0) {
                        bcq_j_ws(&c);
                        int64_t iv = -1;
                        if (c.p < c.end && *c.p == '[') {
                            if (bcq_j_eat(&c, '[') && bcq_j_i64(&c, &iv)) gen_eos_id = (int)iv;
                            while (c.p < c.end && *c.p != ']') c.p++;
                            bcq_j_eat(&c, ']');
                        } else if (bcq_j_i64(&c, &iv)) {
                            gen_eos_id = (int)iv;
                        }
                    } else if (strcmp(kbuf, "temperature") == 0) {
                        double v = 0; if (bcq_j_f64(&c, &v)) { e->sampling_temp = (float)v; e->sampling_temp_set = true; }
                    } else if (strcmp(kbuf, "top_k") == 0) {
                        int64_t v = 0; if (bcq_j_i64(&c, &v)) { e->sampling_top_k = (int)v; e->sampling_top_k_set = true; }
                    } else if (strcmp(kbuf, "top_p") == 0) {
                        double v = 0; if (bcq_j_f64(&c, &v)) { e->sampling_top_p = (float)v; e->sampling_top_p_set = true; }
                    } else {
                        if (!bcq_j_skip(&c)) break;
                    }
                    if (!bcq_j_eat(&c, ',')) break;
                }
            }
            free(kbuf);
            free(gtxt);
        }
    }

    /* Optional config.json for ple_eos_id / ple_image_id */
    uint32_t cfg_eos_id = 248044u, cfg_img_id = 248056u;
    {
        size_t dlen = strlen(dir);
        char *cpath = xmalloc(dlen + 24);
        snprintf(cpath, dlen + 24, "%s/config.json", dir);
        size_t clen = 0;
        char *ctxt = bcq_read_file(cpath, &clen);
        free(cpath);
        if (ctxt) {
            bcq_jcur c = { ctxt, ctxt + clen };
            char *kbuf = NULL, *fbuf = NULL;
            size_t kcap = 0, klen = 0, fcap = 0, flen = 0;
            if (bcq_j_eat(&c, '{') && !bcq_j_eat(&c, '}')) {
                for (;;) {
                    if (!bcq_j_str_buf(&c, &kbuf, &kcap, &klen) || !bcq_j_eat(&c, ':')) break;
                    if (strcmp(kbuf, "image_token_id") == 0) {
                        int64_t iv = 0; if (bcq_j_i64(&c, &iv)) cfg_img_id = (uint32_t)iv;
                    } else if (strcmp(kbuf, "text_config") == 0) {
                        if (bcq_j_eat(&c, '{') && !bcq_j_eat(&c, '}')) {
                            for (;;) {
                                if (!bcq_j_str_buf(&c, &fbuf, &fcap, &flen) || !bcq_j_eat(&c, ':')) break;
                                if (strcmp(fbuf, "eos_token_id") == 0) {
                                    int64_t iv = 0; if (bcq_j_i64(&c, &iv)) cfg_eos_id = (uint32_t)iv;
                                } else if (!bcq_j_skip(&c)) break;
                                if (!bcq_j_eat(&c, ',')) break;
                            }
                            bcq_j_eat(&c, '}');
                        }
                    } else if (!bcq_j_skip(&c)) break;
                    if (!bcq_j_eat(&c, ',')) break;
                }
            }
            free(kbuf); free(fbuf); free(ctxt);
        }
    }

    /* Optional chat_template.jinja (if user did not override --chat-template) */
    if (!e->chat_template) {
        size_t dlen = strlen(dir);
        char *tpath = xmalloc(dlen + 32);
        snprintf(tpath, dlen + 32, "%s/chat_template.jinja", dir);
        size_t tlen = 0;
        char *ttxt = bcq_read_file(tpath, &tlen);
        free(tpath);
        if (ttxt && tlen > 0) {
            char err[256] = {0};
            if (p36_jinja_validate(ttxt, err, sizeof(err))) {
                e->chat_template = ttxt;
            } else {
                fprintf(stderr, "p36: BCQ: chat_template.jinja is not supported here (%s); using the built-in Qwen format\n",
                        err[0] ? err : "invalid");
                free(ttxt);
            }
        } else {
            free(ttxt);
        }
    }

    /* Load HF tokenizer.json */
    if (!p36_bcq_vocab_load(&e->vocab, dir, gen_eos_id)) {
        free(mf.tensors);
        return false;
    }

    /* Open trunk.safetensors & head.safetensors */
    size_t dlen = strlen(dir);
    char *trunk_path = xmalloc(dlen + 32);
    char *head_path = xmalloc(dlen + 32);
    snprintf(trunk_path, dlen + 32, "%s/trunk.safetensors", dir);
    snprintf(head_path, dlen + 32, "%s/head.safetensors", dir);
    bcq_st_file trunk_st, head_st;
    if (!bcq_st_open(&trunk_st, trunk_path)) {
        fprintf(stderr, "p36: BCQ: cannot open %s\n", trunk_path);
        free(trunk_path); free(head_path); free(mf.tensors);
        return false;
    }
    if (!bcq_st_open(&head_st, head_path)) {
        fprintf(stderr, "p36: BCQ: cannot open %s\n", head_path);
        bcq_st_close(&trunk_st, false);
        free(trunk_path); free(head_path); free(mf.tensors);
        return false;
    }
    free(trunk_path);
    free(head_path);

    /* Allocate raw host arena (~16 MiB is plenty for ~11 MiB of norms + output_hc F16 + conv1d) */
    bcq_raw_builder rb;
    memset(&rb, 0, sizeof(rb));
    rb.cap = 16u << 20;
    rb.buf = xcalloc(1, (size_t)rb.cap);
    rb.cap_tensors = 1024u;
    rb.tensors = xcalloc(rb.cap_tensors, sizeof(*rb.tensors));

    /* Keep head.safetensors mapped on e->model for host-side embed_tokens_bf16 */
    e->model.bcq_head_fd = head_st.fd;
    e->model.bcq_head_map = head_st.map;
    e->model.bcq_head_size = head_st.file_size;

    p36_weights *w = &e->weights;
    p36_qwen4_weights *q = &g_p36_qwen4;
    memset(w, 0, sizeof(*w));
    memset(q, 0, sizeof(*q));
    q->ple_model.fd = -1;

    /* Embed tokens (BF16 in head.safetensors, host-only mmap) */
    {
        const bcq_tmeta *tm = bcq_mf_find(&mf, "embed_tokens.weight");
        const bcq_st_entry *se = tm ? bcq_st_find(&head_st, tm->key) : NULL;
        if (!tm || !se) p36_die("BCQ: missing embed_tokens.weight in head.safetensors");
        uint64_t abs_off = head_st.data_base + se->off_start;
        uint64_t nbytes = se->off_end - se->off_start;
        w->token_embd = bcq_add_tensor_slot(&rb, "token_embd.weight", P36_TENSOR_BF16,
                                            2, P36_N_EMBD, P36_N_VOCAB, abs_off, nbytes, -1, true);
#ifdef MADV_RANDOM
        madvise((void *)(head_st.map + abs_off), (size_t)nbytes, MADV_RANDOM);
#endif
    }

    /* Copy raw trunk tensors into host arena */
    q->output_hc_norm = bcq_copy_raw_tensor(&rb, &trunk_st, &mf, "hyper_connection_mixer.hc_norm.weight",
                                            P36_TENSOR_F32, 1, P36_Q4_HC * P36_N_EMBD, 0, 0);
#ifdef P36_NO_GPU
    q->output_hc_down = bcq_copy_raw_tensor(&rb, &trunk_st, &mf, "hyper_connection_mixer.input_mix_weight_down.weight",
                                            P36_TENSOR_F16, 2, P36_Q4_HC * P36_N_EMBD, P36_Q4_HC_LOW_RANK, 0);
    q->output_hc_up   = bcq_copy_raw_tensor(&rb, &trunk_st, &mf, "hyper_connection_mixer.input_mix_weight_up.weight",
                                            P36_TENSOR_F16, 2, P36_Q4_HC_LOW_RANK, P36_Q4_HC * P36_N_EMBD, 0);
#endif

    q->ple_norm_key   = bcq_copy_raw_tensor(&rb, &trunk_st, &mf, "layers.1.ple.norm_key.weight",
                                            P36_TENSOR_F32, 1, P36_Q4_HC * P36_N_EMBD, 0, 0);
    q->ple_norm_query = bcq_copy_raw_tensor(&rb, &trunk_st, &mf, "layers.1.ple.norm_query.weight",
                                            P36_TENSOR_F32, 1, P36_Q4_HC * P36_N_EMBD, 0, 0);
    q->ple_norm_conv  = bcq_copy_raw_tensor(&rb, &trunk_st, &mf, "layers.1.ple.norm_conv.weight",
                                            P36_TENSOR_F32, 1, P36_Q4_HC * P36_N_EMBD, 0, 0);
    q->ple_conv1d     = bcq_copy_raw_tensor(&rb, &trunk_st, &mf, "layers.1.ple.conv1d.weight",
                                            P36_TENSOR_BF16, 2, P36_N_SSM_CONV, P36_Q4_HC * P36_N_EMBD, 2);

    /* PLE hash parameters from trunk.safetensors */
    {
        const bcq_tmeta *tm_m = bcq_mf_find(&mf, "layers.1.ple.ple_embedding.layer_multipliers");
        const bcq_tmeta *tm_o = bcq_mf_find(&mf, "layers.1.ple.ple_embedding.ngram_heads_offsets");
        const bcq_tmeta *tm_v = bcq_mf_find(&mf, "layers.1.ple.ple_embedding.ngram_heads_vocab_sizes");
        const bcq_st_entry *sm = tm_m ? bcq_st_find(&trunk_st, tm_m->key) : NULL;
        const bcq_st_entry *so = tm_o ? bcq_st_find(&trunk_st, tm_o->key) : NULL;
        const bcq_st_entry *sv = tm_v ? bcq_st_find(&trunk_st, tm_v->key) : NULL;
        if (!sm || !so || !sv) p36_die("BCQ: missing PLE hash tables in trunk.safetensors");
        memcpy(q->ple_mult,   bcq_st_ptr(&trunk_st, sm, NULL), sizeof(q->ple_mult));
        memcpy(q->ple_offset, bcq_st_ptr(&trunk_st, so, NULL), sizeof(q->ple_offset));
        memcpy(q->ple_vocab,  bcq_st_ptr(&trunk_st, sv, NULL), sizeof(q->ple_vocab));
        q->ple_eos_id = cfg_eos_id;
        q->ple_image_id = cfg_img_id;
    }

    for (uint32_t il = 0; il < P36_N_LAYER; il++) {
        p36_layer_weights *l = &w->layer[il];
        p36_qwen4_layer *ql = &q->layer[il];
        char nm[128];
        l->kind = p36_layer_is_full_attention(il) ? P36_LAYER_FULL_ATTN : P36_LAYER_RECURRENT;
        snprintf(nm, sizeof(nm), "layers.%u.attn_hyper_connection.hc_norm.weight", il);
        ql->hc_attn_norm = bcq_copy_raw_tensor(&rb, &trunk_st, &mf, nm, P36_TENSOR_F32, 1, P36_Q4_HC * P36_N_EMBD, 0, 0);
        snprintf(nm, sizeof(nm), "layers.%u.mlp_hyper_connection.hc_norm.weight", il);
        ql->hc_ffn_norm  = bcq_copy_raw_tensor(&rb, &trunk_st, &mf, nm, P36_TENSOR_F32, 1, P36_Q4_HC * P36_N_EMBD, 0, 0);
        if (l->kind == P36_LAYER_FULL_ATTN) {
            snprintf(nm, sizeof(nm), "layers.%u.self_attn.q_norm.weight", il);
            l->attn_q_norm = bcq_copy_raw_tensor(&rb, &trunk_st, &mf, nm, P36_TENSOR_F32, 1, P36_N_HEAD_DIM, 0, 0);
            snprintf(nm, sizeof(nm), "layers.%u.self_attn.k_norm.weight", il);
            l->attn_k_norm = bcq_copy_raw_tensor(&rb, &trunk_st, &mf, nm, P36_TENSOR_F32, 1, P36_N_HEAD_DIM, 0, 0);
            snprintf(nm, sizeof(nm), "layers.%u.self_attn.indexer.q_layernorm.weight", il);
            ql->idx_q_norm = bcq_copy_raw_tensor(&rb, &trunk_st, &mf, nm, P36_TENSOR_F32, 1, 128, 0, 0);
            snprintf(nm, sizeof(nm), "layers.%u.self_attn.indexer.k_layernorm.weight", il);
            ql->idx_k_norm = bcq_copy_raw_tensor(&rb, &trunk_st, &mf, nm, P36_TENSOR_F32, 1, 128, 0, 0);
        } else {
            snprintf(nm, sizeof(nm), "layers.%u.linear_attn.A_log", il);
            l->ssm_a = bcq_copy_raw_tensor(&rb, &trunk_st, &mf, nm, P36_TENSOR_F32, 1, P36_N_SSM_DT_RANK, 0, 1);
            snprintf(nm, sizeof(nm), "layers.%u.linear_attn.conv1d.weight", il);
            l->ssm_conv1d = bcq_copy_raw_tensor(&rb, &trunk_st, &mf, nm, P36_TENSOR_F32, 2, P36_N_SSM_CONV, P36_N_SSM_CONV_DIM, 0);
            snprintf(nm, sizeof(nm), "layers.%u.linear_attn.dt_bias", il);
            l->ssm_dt = bcq_copy_raw_tensor(&rb, &trunk_st, &mf, nm, P36_TENSOR_F32, 1, P36_N_SSM_DT_RANK, 0, 0);
            snprintf(nm, sizeof(nm), "layers.%u.linear_attn.norm.weight", il);
            l->ssm_norm = bcq_copy_raw_tensor(&rb, &trunk_st, &mf, nm, P36_TENSOR_F32, 1, P36_N_SSM_STATE, 0, 0);
        }
    }

    /* Optional Qwen4 BCQ MTP companion pack (opened before finalizing raw arena so norms prewarm together) */
    bcq_st_file mtp_st;
    memset(&mtp_st, 0, sizeof(mtp_st));
    bool has_mtp_file = false;
    char *mtp_path_buf = NULL;
#ifndef P36_NO_GPU
    if (p36_backend_uses_graph(opt->backend)) {
        if (opt->mtp_path && opt->mtp_path[0]) {
            mtp_path_buf = p36_strdup(opt->mtp_path);
        } else if (opt->mtp_draft_tokens > 1) {
            mtp_path_buf = xmalloc(dlen + 32);
            snprintf(mtp_path_buf, dlen + 32, "%s/mtp.safetensors", dir);
            struct stat mst;
            if (stat(mtp_path_buf, &mst) != 0) {
                free(mtp_path_buf);
                mtp_path_buf = NULL;
            }
        }
        if (mtp_path_buf) {
            if (!bcq_st_open(&mtp_st, mtp_path_buf)) {
                fprintf(stderr, "p36: BCQ: failed to open MTP pack %s\n", mtp_path_buf);
                free(mtp_path_buf);
                bcq_st_close(&trunk_st, false);
                free(mf.tensors);
                return false;
            }
            has_mtp_file = true;
            /* Copy the 9 tiny F32 MTP norms (~140 KiB) into e->model's raw arena */
            p36_layer_weights *ml = &q->mtp_layer;
            p36_qwen4_layer *mql = &q->layer[P36_N_LAYER];
            memset(ml, 0, sizeof(*ml));
            memset(mql, 0, sizeof(*mql));
            ml->kind = P36_LAYER_FULL_ATTN;
            q->mtp_pre_fc_norm_emb = bcq_mtp_copy_f32(&rb, &mtp_st, "mtp__pre_fc_norm_embedding__weight", P36_N_EMBD);
            q->mtp_pre_fc_norm_h   = bcq_mtp_copy_f32(&rb, &mtp_st, "mtp__pre_fc_norm_hidden__weight", P36_Q4_HC * P36_N_EMBD);
            q->mtp_head_hc_norm    = bcq_mtp_copy_f32(&rb, &mtp_st, "mtp__hyper_connection_mixer__hc_norm__weight", P36_Q4_HC * P36_N_EMBD);
            mql->hc_attn_norm      = bcq_mtp_copy_f32(&rb, &mtp_st, "mtp__layers__0__attn_hyper_connection__hc_norm__weight", P36_Q4_HC * P36_N_EMBD);
            mql->hc_ffn_norm       = bcq_mtp_copy_f32(&rb, &mtp_st, "mtp__layers__0__mlp_hyper_connection__hc_norm__weight", P36_Q4_HC * P36_N_EMBD);
            ml->attn_q_norm        = bcq_mtp_copy_f32(&rb, &mtp_st, "mtp__layers__0__self_attn__q_norm__weight", P36_N_HEAD_DIM);
            ml->attn_k_norm        = bcq_mtp_copy_f32(&rb, &mtp_st, "mtp__layers__0__self_attn__k_norm__weight", P36_N_HEAD_DIM);
            mql->idx_q_norm        = bcq_mtp_copy_f32(&rb, &mtp_st, "mtp__layers__0__self_attn__indexer__q_layernorm__weight", 128u);
            mql->idx_k_norm        = bcq_mtp_copy_f32(&rb, &mtp_st, "mtp__layers__0__self_attn__indexer__k_layernorm__weight", 128u);
        }
    }
#endif

    /* Finalize raw host arena on e->model */
    e->model.bcq_raw_arena = rb.buf;
    e->model.bcq_raw_size = rb.used;
    e->model.map = rb.buf;
    e->model.size = rb.used;
    e->model.file_size = rb.used;

#ifndef P36_NO_GPU
    uint64_t total_gpu_bytes = 0;
    if (p36_backend_uses_graph(opt->backend)) {
        p36_gpu_bcq_reset();

        /* Collect sign masks from trunk.safetensors */
        bcq_sign_entry *sign_tab = NULL;
        uint32_t n_signs = 0, cap_signs = 0;
        uint32_t *sign_words = NULL;
        uint32_t total_sign_words = 0, cap_sign_words = 0;
        for (uint32_t i = 0; i < trunk_st.n_entries; i++) {
            const bcq_st_entry *se = &trunk_st.entries[i];
            if (strncmp(se->name, "signs__", 7) != 0) continue;
            uint64_t nb = 0;
            const uint8_t *ptr = bcq_st_ptr(&trunk_st, se, &nb);
            uint32_t nw = (uint32_t)(nb / 4u);
            if (n_signs == cap_signs) {
                cap_signs = cap_signs ? cap_signs * 2u : 64u;
                sign_tab = xrealloc(sign_tab, (size_t)cap_signs * sizeof(*sign_tab));
            }
            snprintf(sign_tab[n_signs].key, sizeof(sign_tab[n_signs].key), "%s", se->name);
            sign_tab[n_signs].word_off = total_sign_words;
            n_signs++;
            if (total_sign_words + nw > cap_sign_words) {
                cap_sign_words = cap_sign_words ? cap_sign_words * 2u : 4096u;
                while (total_sign_words + nw > cap_sign_words) cap_sign_words *= 2u;
                sign_words = xrealloc(sign_words, (size_t)cap_sign_words * sizeof(uint32_t));
            }
            memcpy(sign_words + total_sign_words, ptr, (size_t)nb);
            total_sign_words += nw;
        }

        /* Plan BCQ Vulkan arena blocks (exact sizing, <= 2 GiB per BO) */
        uint64_t *plan = xmalloc((mf.n_tensors + P36_N_LAYER * 2u + 64u) * sizeof(uint64_t));
        uint32_t n_plan = 0;
        plan[n_plan++] = 512u; /* cb_gu */
        plan[n_plan++] = 512u; /* cb_dn */
        plan[n_plan++] = total_sign_words ? (uint64_t)total_sign_words * 4u : 4u;
        /* The manifest order is NOT the upload order. Never cut a block
         * inside a layer on the strength of the manifest order: the next
         * upload may no longer fit. HC head + PLE precede all layers. */
        uint64_t groups[P36_N_LAYER + 2u];
        memset(groups, 0, sizeof(groups));
        for (uint32_t i = 0; i < mf.n_tensors; i++) {
            const bcq_tmeta *tm = &mf.tensors[i];
            if (strcmp(tm->codec, "bf16_u16") == 0) continue;
            if (strcmp(tm->codec, "raw") == 0) {
                if (strcmp(tm->name, "hyper_connection_mixer.input_mix_weight_down.weight") != 0 &&
                    strcmp(tm->name, "hyper_connection_mixer.input_mix_weight_up.weight") != 0)
                    continue;
            }
            if (strstr(tm->name, ".block_inject_weight.weight")) continue; /* merged into down */
            uint64_t sz = tm->nbytes;
            if (strstr(tm->name, ".input_mix_weight_down.weight") && strncmp(tm->name, "layers.", 7) == 0)
                sz += 33280u; /* +4 rows q8r inject */
            unsigned group = 0, index;
            if (!strcmp(tm->name, "lm_head.weight")) group = P36_N_LAYER + 1u;
            else if (!strstr(tm->name, ".ple.") && sscanf(tm->name, "layers.%u", &index) == 1
                     && index < P36_N_LAYER) group = index + 1u;
            groups[group] += (sz + 255ull) & ~255ull;
            total_gpu_bytes += sz;
        }
        for (unsigned i = 0; i < P36_N_LAYER + 2u; ++i)
            if (groups[i]) plan[n_plan++] = groups[i];
        if (mf.has_fh) {
            plan[n_plan++] = (uint64_t)mf.fh_n_clusters * P36_N_EMBD * sizeof(uint16_t);
            plan[n_plan++] = (uint64_t)P36_N_VOCAB * sizeof(uint32_t);
            total_gpu_bytes += (uint64_t)mf.fh_n_clusters * P36_N_EMBD * sizeof(uint16_t) +
                               (uint64_t)P36_N_VOCAB * sizeof(uint32_t);
        }
        for (uint32_t il = 0; il < P36_N_LAYER; il++) {
            uint64_t hr_bytes = il < hr_count ? hr_arena[il] : mf.layers[il].blob_bytes;
            if (hr_bytes) plan[n_plan++] = hr_bytes;
            plan[n_plan++] = 256u * 8u * 4u;
            total_gpu_bytes += hr_bytes + 8192u;
        }
        if (has_mtp_file && !hrdyn04_enabled()) {
            uint64_t mtp_group = 0;
            for (uint32_t i = 0; i < mtp_st.n_entries; i++) {
                const bcq_st_entry *se = &mtp_st.entries[i];
                if (strstr(se->name, "norm") && !strstr(se->name, "down") && !strstr(se->name, "up")) continue;
                uint64_t sz = se->off_end - se->off_start;
                mtp_group += (sz + 255ull) & ~255ull;
            }
            if (mtp_group) plan[n_plan++] = mtp_group;
        }
        if (!p36_gpu_bcq_arena_plan(plan, n_plan)) {
            free(plan); free(sign_tab); free(sign_words);
            bcq_st_close(&trunk_st, true);
            free(mf.tensors);
            return false;
        }
        free(plan);

        /* Upload codebooks */
        uint32_t cb_gu[128] = {0}, cb_dn[128] = {0};
        for (int i = 0; i < 16; i++) {
            uint16_t h = p36_f32_to_f16((float)mf.nf4[i]);
            cb_gu[i] = (uint32_t)h;
            cb_dn[i] = (uint32_t)h;
            cb_gu[32 + i] = (uint32_t)p36_f32_to_f16((float)mf.cb_gu_pv2[i][0]) |
                            ((uint32_t)p36_f32_to_f16((float)mf.cb_gu_pv2[i][1]) << 16);
            cb_dn[32 + i] = (uint32_t)p36_f32_to_f16((float)mf.cb_dn_pv2[i][0]) |
                            ((uint32_t)p36_f32_to_f16((float)mf.cb_dn_pv2[i][1]) << 16);
        }
        for (int i = 0; i < 32; i++) {
            cb_gu[64 + i] = (uint32_t)p36_f32_to_f16((float)mf.cb_gu_pv25[i][0]) |
                            ((uint32_t)p36_f32_to_f16((float)mf.cb_gu_pv25[i][1]) << 16);
            cb_dn[64 + i] = (uint32_t)p36_f32_to_f16((float)mf.cb_dn_pv25[i][0]) |
                            ((uint32_t)p36_f32_to_f16((float)mf.cb_dn_pv25[i][1]) << 16);
        }
        if (!p36_gpu_bcq_set_codebooks(cb_gu, cb_dn) ||
            !p36_gpu_bcq_set_signs(sign_words, total_sign_words)) {
            free(sign_tab); free(sign_words);
            bcq_st_close(&trunk_st, true);
            free(mf.tensors);
            return false;
        }
        free(sign_words);

        /* Upload output_hc_{down,up} (raw F16) into BCQ wave32 F16 dense path */
        {
            const bcq_tmeta *td = bcq_mf_find(&mf, "hyper_connection_mixer.input_mix_weight_down.weight");
            const bcq_tmeta *tu = bcq_mf_find(&mf, "hyper_connection_mixer.input_mix_weight_up.weight");
            const bcq_st_entry *sd = td ? bcq_st_find(&trunk_st, td->key) : NULL;
            const bcq_st_entry *su = tu ? bcq_st_find(&trunk_st, tu->key) : NULL;
            if (!sd || !su) p36_die("BCQ: missing output_hc down/up in trunk.safetensors");
            uint64_t bd = 0, bu = 0;
            const uint8_t *pd = bcq_st_ptr(&trunk_st, sd, &bd);
            const uint8_t *pu = bcq_st_ptr(&trunk_st, su, &bu);
            int32_t id_d = p36_gpu_bcq_register_dense(pd, bd, 16u, P36_Q4_HC_LOW_RANK, P36_Q4_HC * P36_N_EMBD, 0, 0, 1, 0, false);
            int32_t id_u = p36_gpu_bcq_register_dense(pu, bu, 16u, P36_Q4_HC * P36_N_EMBD, P36_Q4_HC_LOW_RANK, 0, 0, 1, 0, false);
            if (id_d < 0 || id_u < 0) p36_die("BCQ: GPU upload failed for output_hc F16");
            q->output_hc_down = bcq_add_tensor_slot(&rb, td->name, P36_TENSOR_BCQ_F16, 2,
                                                    P36_Q4_HC * P36_N_EMBD, P36_Q4_HC_LOW_RANK, 0, bd, id_d, false);
            q->output_hc_up   = bcq_add_tensor_slot(&rb, tu->name, P36_TENSOR_BCQ_F16, 2,
                                                    P36_Q4_HC_LOW_RANK, P36_Q4_HC * P36_N_EMBD, 0, bu, id_u, false);
        }

        /* Upload dense BCQ tensors from trunk.safetensors */
        q->ple_key   = bcq_upload_dense_tensor(&rb, &trunk_st, &mf, "layers.1.ple.key_proj.weight",
                                               sign_tab, n_signs, P36_N_EMBD, P36_Q4_HC * P36_N_EMBD);
        q->ple_value = bcq_upload_dense_tensor(&rb, &trunk_st, &mf, "layers.1.ple.value_proj.weight",
                                               sign_tab, n_signs, P36_N_EMBD, P36_N_EMBD);
        for (uint32_t il = 0; il < P36_N_LAYER; il++) {
            p36_layer_weights *l = &w->layer[il];
            p36_qwen4_layer *ql = &q->layer[il];
            char nm1[128], nm2[128];
            snprintf(nm1, sizeof(nm1), "layers.%u.attn_hyper_connection.input_mix_weight_down.weight", il);
            snprintf(nm2, sizeof(nm2), "layers.%u.attn_hyper_connection.block_inject_weight.weight", il);
            ql->hc_attn_down_inject = bcq_upload_merged_hc_down_inject(&rb, &trunk_st, &mf, nm1, nm2);
            snprintf(nm1, sizeof(nm1), "layers.%u.attn_hyper_connection.input_mix_weight_up.weight", il);
            ql->hc_attn_up = bcq_upload_dense_tensor(&rb, &trunk_st, &mf, nm1, sign_tab, n_signs,
                                                     P36_Q4_HC_LOW_RANK, P36_Q4_HC * P36_N_EMBD);
            snprintf(nm1, sizeof(nm1), "layers.%u.mlp_hyper_connection.input_mix_weight_down.weight", il);
            snprintf(nm2, sizeof(nm2), "layers.%u.mlp_hyper_connection.block_inject_weight.weight", il);
            ql->hc_ffn_down_inject = bcq_upload_merged_hc_down_inject(&rb, &trunk_st, &mf, nm1, nm2);
            snprintf(nm1, sizeof(nm1), "layers.%u.mlp_hyper_connection.input_mix_weight_up.weight", il);
            ql->hc_ffn_up = bcq_upload_dense_tensor(&rb, &trunk_st, &mf, nm1, sign_tab, n_signs,
                                                    P36_Q4_HC_LOW_RANK, P36_Q4_HC * P36_N_EMBD);
            if (l->kind == P36_LAYER_FULL_ATTN) {
                snprintf(nm1, sizeof(nm1), "layers.%u.self_attn.q_proj.weight", il);
                l->attn_q = bcq_upload_dense_tensor(&rb, &trunk_st, &mf, nm1, sign_tab, n_signs,
                                                    P36_N_EMBD, P36_N_HEAD * P36_N_HEAD_DIM * 2u);
                snprintf(nm1, sizeof(nm1), "layers.%u.self_attn.k_proj.weight", il);
                l->attn_k = bcq_upload_dense_tensor(&rb, &trunk_st, &mf, nm1, sign_tab, n_signs,
                                                    P36_N_EMBD, P36_N_HEAD_KV * P36_N_HEAD_DIM);
                snprintf(nm1, sizeof(nm1), "layers.%u.self_attn.v_proj.weight", il);
                l->attn_v = bcq_upload_dense_tensor(&rb, &trunk_st, &mf, nm1, sign_tab, n_signs,
                                                    P36_N_EMBD, P36_N_HEAD_KV * P36_N_VALUE_DIM);
                snprintf(nm1, sizeof(nm1), "layers.%u.self_attn.o_proj.weight", il);
                l->attn_output = bcq_upload_dense_tensor(&rb, &trunk_st, &mf, nm1, sign_tab, n_signs,
                                                         P36_N_SSM_INNER, P36_N_EMBD);
                snprintf(nm1, sizeof(nm1), "layers.%u.self_attn.indexer.index_qk_proj.weight", il);
                ql->idx_q_proj = bcq_upload_dense_tensor(&rb, &trunk_st, &mf, nm1, sign_tab, n_signs,
                                                         P36_N_EMBD, 640u);
            } else {
                snprintf(nm1, sizeof(nm1), "layers.%u.linear_attn.in_proj_qkv.weight", il);
                l->attn_qkv = bcq_upload_dense_tensor(&rb, &trunk_st, &mf, nm1, sign_tab, n_signs,
                                                      P36_N_EMBD, P36_N_SSM_CONV_DIM);
                snprintf(nm1, sizeof(nm1), "layers.%u.linear_attn.in_proj_z.weight", il);
                l->attn_gate = bcq_upload_dense_tensor(&rb, &trunk_st, &mf, nm1, sign_tab, n_signs,
                                                       P36_N_EMBD, P36_N_SSM_INNER);
                snprintf(nm1, sizeof(nm1), "layers.%u.linear_attn.in_proj_b.weight", il);
                l->ssm_beta = bcq_upload_dense_tensor(&rb, &trunk_st, &mf, nm1, sign_tab, n_signs,
                                                      P36_N_EMBD, P36_N_SSM_DT_RANK);
                snprintf(nm1, sizeof(nm1), "layers.%u.linear_attn.in_proj_a.weight", il);
                l->ssm_alpha = bcq_upload_dense_tensor(&rb, &trunk_st, &mf, nm1, sign_tab, n_signs,
                                                       P36_N_EMBD, P36_N_SSM_DT_RANK);
                snprintf(nm1, sizeof(nm1), "layers.%u.linear_attn.out_proj.weight", il);
                l->ssm_out = bcq_upload_dense_tensor(&rb, &trunk_st, &mf, nm1, sign_tab, n_signs,
                                                     P36_N_SSM_INNER, P36_N_EMBD);
            }
            snprintf(nm1, sizeof(nm1), "layers.%u.mlp.gate.weight", il);
            l->ffn_gate_inp = bcq_upload_dense_tensor(&rb, &trunk_st, &mf, nm1, sign_tab, n_signs,
                                                      P36_N_EMBD, P36_N_EXPERT);
            snprintf(nm1, sizeof(nm1), "layers.%u.mlp.shared_expert_gate.weight", il);
            l->ffn_gate_inp_shexp = bcq_upload_dense_tensor(&rb, &trunk_st, &mf, nm1, sign_tab, n_signs,
                                                            P36_N_EMBD, 1u);
            snprintf(nm1, sizeof(nm1), "layers.%u.mlp.shared_expert.gate_proj.weight", il);
            l->ffn_gate_shexp = bcq_upload_dense_tensor(&rb, &trunk_st, &mf, nm1, sign_tab, n_signs,
                                                        P36_N_EMBD, P36_N_FF_SHARED);
            snprintf(nm1, sizeof(nm1), "layers.%u.mlp.shared_expert.up_proj.weight", il);
            l->ffn_up_shexp = bcq_upload_dense_tensor(&rb, &trunk_st, &mf, nm1, sign_tab, n_signs,
                                                      P36_N_EMBD, P36_N_FF_SHARED);
            snprintf(nm1, sizeof(nm1), "layers.%u.mlp.shared_expert.down_proj.weight", il);
            l->ffn_down_shexp = bcq_upload_dense_tensor(&rb, &trunk_st, &mf, nm1, sign_tab, n_signs,
                                                        P36_N_FF_SHARED, P36_N_EMBD);
        }

        /* Upload lm_head from head.safetensors, then drop its pages from OS page cache */
        w->output = bcq_upload_dense_tensor(&rb, &head_st, &mf, "lm_head.weight",
                                            sign_tab, n_signs, P36_N_EMBD, P36_N_VOCAB);
        if (mf.has_fh) {
            const bcq_st_entry *sp = bcq_st_find(&head_st, mf.fh_perm_key);
            const bcq_st_entry *sc = bcq_st_find(&head_st, mf.fh_centroids_key);
            if (!sp || !sc) p36_die("BCQ: missing FlashHead perm/centroids in head.safetensors");
            uint64_t bp = 0, bc = 0;
            const uint32_t *pp = (const uint32_t *)bcq_st_ptr(&head_st, sp, &bp);
            const uint8_t  *pc = bcq_st_ptr(&head_st, sc, &bc);
            if (bp != (uint64_t)P36_N_VOCAB * sizeof(uint32_t) ||
                bc != (uint64_t)mf.fh_n_clusters * P36_N_EMBD * sizeof(uint16_t)) {
                p36_die("BCQ: FlashHead perm/centroids size mismatch");
            }
            if (!p36_gpu_bcq_register_flashhead(w->output->bcq_id, pp, P36_N_VOCAB,
                                                pc, mf.fh_n_clusters, P36_N_EMBD)) {
                p36_die("BCQ: FlashHead GPU registration failed");
            }
            fprintf(stderr, "p36: BCQ FlashHead registered (%u clusters x %u rows, %.2f MiB overhead)\n",
                    mf.fh_n_clusters, mf.fh_cluster_size, (double)(bp + bc) / 1048576.0);
        }
        {
            const char *drop_keys[3] = { "lm_head", mf.has_fh ? mf.fh_perm_key : NULL,
                                         mf.has_fh ? mf.fh_centroids_key : NULL };
            for (int dk = 0; dk < 3; dk++) {
                if (!drop_keys[dk]) continue;
                const bcq_st_entry *se = bcq_st_find(&head_st, drop_keys[dk]);
                if (se) {
#ifdef MADV_DONTNEED
                    uintptr_t pg = (uintptr_t)sysconf(_SC_PAGESIZE);
                    uintptr_t a0 = ((uintptr_t)(head_st.map + head_st.data_base + se->off_start) + pg - 1u) & ~(pg - 1u);
                    uintptr_t a1 = ((uintptr_t)(head_st.map + head_st.data_base + se->off_end)) & ~(pg - 1u);
                    if (a1 > a0) (void)madvise((void *)a0, (size_t)(a1 - a0), MADV_DONTNEED);
#endif
#ifdef POSIX_FADV_DONTNEED
                    (void)posix_fadvise(head_st.fd, (off_t)(head_st.data_base + se->off_start),
                                        (off_t)(se->off_end - se->off_start), POSIX_FADV_DONTNEED);
#endif
                }
            }
        }

        /* Release trunk.safetensors before streaming experts into VRAM */
        bcq_st_close(&trunk_st, true);

        /* Stream 40 x experts_LL.safetensors -> VRAM -> munmap+fadvise */
        char *epath = xmalloc(dlen + 64);
        for (uint32_t il = 0; il < P36_N_LAYER; il++) {
            const bcq_lmeta *lm = &mf.layers[il];
            snprintf(epath, dlen + 64, "%s/%s", dir, lm->experts_file);
            bcq_st_file est;
            if (!bcq_st_open(&est, epath)) {
                fprintf(stderr, "p36: BCQ: cannot open %s\n", epath);
                free(epath); free(sign_tab); free(mf.tensors);
                return false;
            }
            const bcq_st_entry *sb = bcq_st_find(&est, "blob");
            const bcq_st_entry *se = bcq_st_find(&est, "expert_table");
            if (!sb || !se) {
                fprintf(stderr, "p36: BCQ: missing blob/expert_table in %s\n", epath);
                bcq_st_close(&est, true); free(epath); free(sign_tab); free(mf.tensors);
                return false;
            }
            uint64_t bbytes = 0, ebytes = 0;
            const uint8_t *bptr = bcq_st_ptr(&est, sb, &bbytes);
            const uint32_t *eptr = (const uint32_t *)bcq_st_ptr(&est, se, &ebytes);
            if (ebytes != P36_N_EXPERT * 8u * sizeof(uint32_t)) {
                fprintf(stderr, "p36: BCQ: bad expert_table size in %s\n", epath);
                bcq_st_close(&est, true); free(epath); free(sign_tab); free(mf.tensors);
                return false;
            }
            /* Strict expert codec validation */
            for (uint32_t ex = 0; ex < P36_N_EXPERT; ex++) {
                uint32_t c_gu = eptr[ex * 8u + 0u];
                uint32_t c_dn = eptr[ex * 8u + 4u];
                if ((c_gu != 2u && c_gu != 3u && c_gu != 6u) ||
                    (c_dn != 2u && c_dn != 3u && c_dn != 6u)) {
                    fprintf(stderr, "p36: BCQ: unknown expert codec in layer %u expert %u (gu=%u dn=%u)\n",
                            il, ex, c_gu, c_dn);
                    bcq_st_close(&est, true); free(epath); free(sign_tab); free(mf.tensors);
                    return false;
                }
            }
            uint32_t gu_soff = lm->gu_rot ? bcq_find_signs_off(sign_tab, n_signs, lm->gu_signs_key, true) : 0u;
            uint32_t dn_soff = lm->dn_rot ? bcq_find_signs_off(sign_tab, n_signs, lm->dn_signs_key, true) : 0u;
            int rok;
            if (il < hr_count) {
                extern int hr_bank_register(uint32_t, const uint8_t *, uint64_t,
                    const uint8_t *, uint64_t, const uint32_t *, uint32_t, bool, uint32_t, bool);
                rok = bbytes == lm->blob_bytes && P36_N_EMBD == 2048u && P36_N_FF_EXP == 512u &&
                    P36_N_EXPERT == 256u && P36_N_EXPERT_USED == 8u &&
                    hr_bank_register(il, est.map, est.file_size, bptr, bbytes, eptr,
                                     gu_soff, lm->gu_rot, dn_soff, lm->dn_rot);
                if (rok) {
                    (void)madvise((void *)est.map, (size_t)est.file_size, MADV_DONTNEED);
                    est.map = NULL;
                } /* transfer only the mapping, not fd or metadata */
            } else {
                rok = p36_gpu_bcq_register_moe_layer(il, bptr, bbytes, eptr, P36_N_EXPERT * 8u,
                                                     P36_N_EMBD, P36_N_FF_EXP,
                                                     gu_soff, lm->gu_rot, dn_soff, lm->dn_rot);
            }
            bcq_st_close(&est, true);
            if (!rok) {
                fprintf(stderr, "p36: BCQ: GPU upload failed for layer %u experts\n", il);
                free(epath); free(sign_tab); free(mf.tensors);
                return false;
            }
        }
        free(epath);
        free(sign_tab);

        /* Upload optional Qwen4 BCQ MTP companion pack into VRAM */
        if (has_mtp_file) {
            uint64_t mtp_gpu_bytes = 0;
            if (hrdyn04_enabled() && !hrdyn04_begin(mtp_st.map, mtp_st.file_size))
                p36_die("HR_DYNAMIC MTP allocation failed");
            p36_layer_weights *ml = &q->mtp_layer;
            p36_qwen4_layer *mql = &q->layer[P36_N_LAYER];

            /* MTP head HC mixer down/up (raw F16) */
            {
                const bcq_st_entry *sd = bcq_st_find(&mtp_st, "mtp__hyper_connection_mixer__input_mix_weight_down__weight");
                const bcq_st_entry *su = bcq_st_find(&mtp_st, "mtp__hyper_connection_mixer__input_mix_weight_up__weight");
                if (!sd || !su) p36_die("BCQ MTP: missing head HC down/up");
                uint64_t bd = 0, bu = 0;
                const uint8_t *pd = bcq_st_ptr(&mtp_st, sd, &bd);
                const uint8_t *pu = bcq_st_ptr(&mtp_st, su, &bu);
                int32_t id_d = p36_gpu_bcq_register_dense(pd, bd, 16u, P36_Q4_HC_LOW_RANK, P36_Q4_HC * P36_N_EMBD, 0, 0, 1, 0, false);
                int32_t id_u = p36_gpu_bcq_register_dense(pu, bu, 16u, P36_Q4_HC * P36_N_EMBD, P36_Q4_HC_LOW_RANK, 0, 0, 1, 0, false);
                if (id_d < 0 || id_u < 0) p36_die("BCQ MTP: GPU upload failed for head HC F16");
                q->mtp_head_hc_down = bcq_add_tensor_slot(&rb, "mtp.head_hc.down", P36_TENSOR_BCQ_F16, 2,
                                                          P36_Q4_HC * P36_N_EMBD, P36_Q4_HC_LOW_RANK, 0, bd, id_d, false);
                q->mtp_head_hc_up   = bcq_add_tensor_slot(&rb, "mtp.head_hc.up", P36_TENSOR_BCQ_F16, 2,
                                                          P36_Q4_HC_LOW_RANK, P36_Q4_HC * P36_N_EMBD, 0, bu, id_u, false);
                mtp_gpu_bytes += bd + bu;
            }
            q->mtp_fc_emb = bcq_mtp_upload_q8r(&rb, &mtp_st, "mtp__fc_embedding__weight", P36_N_EMBD, P36_N_EMBD, &mtp_gpu_bytes);
            q->mtp_fc_h   = bcq_mtp_upload_q8r(&rb, &mtp_st, "mtp__fc_hidden__weight", P36_N_EMBD, P36_N_EMBD, &mtp_gpu_bytes);
            mql->hc_attn_down_inject = bcq_mtp_upload_merged_hc(&rb, &mtp_st,
                "mtp__layers__0__attn_hyper_connection__input_mix_weight_down__weight",
                "mtp__layers__0__attn_hyper_connection__block_inject_weight__weight", &mtp_gpu_bytes);
            mql->hc_attn_up = bcq_mtp_upload_q8r(&rb, &mtp_st,
                "mtp__layers__0__attn_hyper_connection__input_mix_weight_up__weight",
                P36_Q4_HC_LOW_RANK, P36_Q4_HC * P36_N_EMBD, &mtp_gpu_bytes);
            mql->hc_ffn_down_inject = bcq_mtp_upload_merged_hc(&rb, &mtp_st,
                "mtp__layers__0__mlp_hyper_connection__input_mix_weight_down__weight",
                "mtp__layers__0__mlp_hyper_connection__block_inject_weight__weight", &mtp_gpu_bytes);
            mql->hc_ffn_up = bcq_mtp_upload_q8r(&rb, &mtp_st,
                "mtp__layers__0__mlp_hyper_connection__input_mix_weight_up__weight",
                P36_Q4_HC_LOW_RANK, P36_Q4_HC * P36_N_EMBD, &mtp_gpu_bytes);
            ml->attn_q = bcq_mtp_upload_q8r(&rb, &mtp_st, "mtp__layers__0__self_attn__q_proj__weight",
                P36_N_EMBD, P36_N_HEAD * P36_N_HEAD_DIM * 2u, &mtp_gpu_bytes);
            ml->attn_k = bcq_mtp_upload_q8r(&rb, &mtp_st, "mtp__layers__0__self_attn__k_proj__weight",
                P36_N_EMBD, P36_N_HEAD_KV * P36_N_HEAD_DIM, &mtp_gpu_bytes);
            ml->attn_v = bcq_mtp_upload_q8r(&rb, &mtp_st, "mtp__layers__0__self_attn__v_proj__weight",
                P36_N_EMBD, P36_N_HEAD_KV * P36_N_VALUE_DIM, &mtp_gpu_bytes);
            ml->attn_output = bcq_mtp_upload_q8r(&rb, &mtp_st, "mtp__layers__0__self_attn__o_proj__weight",
                P36_N_SSM_INNER, P36_N_EMBD, &mtp_gpu_bytes);
            mql->idx_q_proj = bcq_mtp_upload_q8r(&rb, &mtp_st, "mtp__layers__0__self_attn__indexer__index_qk_proj__weight",
                P36_N_EMBD, 640u, &mtp_gpu_bytes);
            ml->ffn_gate_inp = bcq_mtp_upload_q8r(&rb, &mtp_st, "mtp__layers__0__mlp__gate__weight",
                P36_N_EMBD, P36_N_EXPERT, &mtp_gpu_bytes);
            ml->ffn_gate_inp_shexp = bcq_mtp_upload_q8r(&rb, &mtp_st, "mtp__layers__0__mlp__shared_expert_gate__weight",
                P36_N_EMBD, 1u, &mtp_gpu_bytes);
            ml->ffn_gate_shexp = bcq_mtp_upload_q8r(&rb, &mtp_st, "mtp__layers__0__mlp__shared_expert__gate_proj__weight",
                P36_N_EMBD, P36_N_FF_SHARED, &mtp_gpu_bytes);
            ml->ffn_up_shexp = bcq_mtp_upload_q8r(&rb, &mtp_st, "mtp__layers__0__mlp__shared_expert__up_proj__weight",
                P36_N_EMBD, P36_N_FF_SHARED, &mtp_gpu_bytes);
            ml->ffn_down_shexp = bcq_mtp_upload_q8r(&rb, &mtp_st, "mtp__layers__0__mlp__shared_expert__down_proj__weight",
                P36_N_FF_SHARED, P36_N_EMBD, &mtp_gpu_bytes);

            /* MTP routed experts -> layer P36_N_LAYER (40) + dedicated sign buffer */
            const bcq_st_entry *sb = bcq_st_find(&mtp_st, "blob");
            const bcq_st_entry *se = bcq_st_find(&mtp_st, "expert_table");
            const bcq_st_entry *sg = bcq_st_find(&mtp_st, "signs__401001__2048");
            const bcq_st_entry *sd = bcq_st_find(&mtp_st, "signs__401002__512");
            if (!sb || !se || !sg || !sd) p36_die("BCQ MTP: missing blob/expert_table/signs");
            uint64_t bbytes = 0, ebytes = 0, gbytes = 0, dbytes = 0;
            const uint8_t  *bptr = bcq_st_ptr(&mtp_st, sb, &bbytes);
            const uint32_t *eptr = (const uint32_t *)bcq_st_ptr(&mtp_st, se, &ebytes);
            const uint32_t *gptr = (const uint32_t *)bcq_st_ptr(&mtp_st, sg, &gbytes);
            const uint32_t *dptr = (const uint32_t *)bcq_st_ptr(&mtp_st, sd, &dbytes);
            if (ebytes != P36_N_EXPERT * 8u * sizeof(uint32_t) || gbytes != 64u * 4u || dbytes != 16u * 4u)
                p36_die("BCQ MTP: bad expert_table or signs size");
            uint32_t mtp_signs[80];
            memcpy(mtp_signs,      gptr, 64u * sizeof(uint32_t));
            memcpy(mtp_signs + 64, dptr, 16u * sizeof(uint32_t));
            if (!p36_gpu_bcq_register_moe_layer(P36_N_LAYER, bptr, bbytes, eptr, P36_N_EXPERT * 8u,
                                                P36_N_EMBD, P36_N_FF_EXP, 0u, true, 64u, true) ||
                !p36_gpu_bcq_set_moe_signs(P36_N_LAYER, mtp_signs, 80u)) {
                p36_die("BCQ MTP: GPU upload failed for MTP experts");
            }
            mtp_gpu_bytes += bbytes + ebytes + sizeof(mtp_signs);
            total_gpu_bytes += mtp_gpu_bytes;
            if (hrdyn04_enabled()) {
                hrdyn04_end();
                mtp_st.map = NULL; /* retained by Vulkan until BCQ reset */
            }
            bcq_st_close(&mtp_st, true);
            q->mtp_bcq_ready = true;
            e->mtp_ready = true;
            e->mtp_model = e->model;
            e->mtp_model.owned = false;
            fprintf(stderr, "p36: BCQ MTP loaded: %s (%.1f MiB GPU weights, draft=%d, margin=%.2f)\n",
                    mtp_path_buf, (double)mtp_gpu_bytes / 1048576.0, e->mtp_draft_tokens, e->mtp_margin);
            free(mtp_path_buf);
            mtp_path_buf = NULL;
        }
    } else {
        bcq_st_close(&trunk_st, false);
        if (has_mtp_file) bcq_st_close(&mtp_st, false);
        free(mtp_path_buf);
    }
#else
    bcq_st_close(&trunk_st, false);
#endif

    /* Free safetensors entry metadata for head_st WITHOUT unmapping head_st.map (owned by e->model) */
    for (uint32_t i = 0; i < head_st.n_entries; i++) free(head_st.entries[i].name);
    free(head_st.entries);

    /* Attach tensor table to e->model */
    e->model.tensors = rb.tensors;
    e->model.n_tensors = rb.n_tensors;
    e->routed_quant_bits = 3;
    e->expert_weights_scale = 1.0f;
    e->mtp_expert_weights_scale = 1.0f;

    /* Map optional ple_ngram.bin (host-only random mmap) */
    if (mf.has_ple) {
        char *ppath = xmalloc(dlen + 64);
        snprintf(ppath, dlen + 64, "%s/%s", dir, mf.ple_file);
        int pfd = open(ppath, O_RDONLY);
        if (pfd >= 0) {
            struct stat psb;
            if (fstat(pfd, &psb) == 0 && (uint64_t)psb.st_size >= mf.ple_size_bytes) {
                void *pmap = mmap(NULL, (size_t)psb.st_size, PROT_READ, MAP_PRIVATE, pfd, 0);
                if (pmap != MAP_FAILED) {
                    q->ple_model.fd = pfd;
                    q->ple_model.map = (const uint8_t *)pmap;
                    q->ple_model.map_len = (uint64_t)psb.st_size;
                    q->ple_model.size = (uint64_t)psb.st_size;
                    q->ple_model.file_size = (uint64_t)psb.st_size;
                    q->ple_model.owned = true;
                    q->ple_model.n_tensors = 1;
                    q->ple_model.tensors = xcalloc(1, sizeof(p36_tensor));
                    uint32_t ptype = strcmp(mf.ple_codec, "q8") == 0 ? P36_TENSOR_BCQ_PLE_Q8 : P36_TENSOR_BCQ_PLE_Q4;
                    q->ple_model.tensors[0] = (p36_tensor){
                        .ndim = 2,
                        .dim = { mf.ple_dim, mf.ple_rows },
                        .type = ptype,
                        .abs_offset = 0,
                        .elements = (uint64_t)mf.ple_dim * mf.ple_rows,
                        .bytes = mf.ple_size_bytes,
                    };
                    q->ple_table = &q->ple_model.tensors[0];
#ifdef MADV_RANDOM
                    madvise(pmap, (size_t)psb.st_size, MADV_RANDOM);
#endif
                    fprintf(stderr, "p36: BCQ PLE n-gram table mapped (%s): %" PRIu64 " rows (%.2f GiB, CPU mmap)\n",
                            mf.ple_codec, mf.ple_rows, (double)mf.ple_size_bytes / 1073741824.0);
                } else {
                    close(pfd);
                }
            } else {
                close(pfd);
            }
        }
        free(ppath);
    }

#ifndef P36_NO_GPU
    if (p36_backend_uses_graph(opt->backend)) {
        p36_gpu_set_quality(opt->quality);
        p36_gpu_set_dense_model(false);
        p36_gpu_set_recurrent_gate_sigmoid(1);
        p36_gpu_set_recurrent_group_interleaved(1);
        p36_gpu_set_ssd_streaming(false);
        /* Prewarm the ~11 MiB raw host arena (norms, conv1d, output_hc F16) into p36_vk.arena */
        if (!p36_vulkan_set_model_spans(e)) {
            free(mf.tensors);
            return false;
        }
        p36_vulkan_prewarm_weights(e);
        if (!p36_gpu_finish_model_cache()) {
            free(mf.tensors);
            return false;
        }
        /* HR_FH_ROUTER=<file> raw f16 [C][2048] trained FlashHead cluster router,
         * used while HR_FH_ROUTER_SWITCH (if set) exists. Registered after every weight upload in its own
         * buffer (the loan arena is planned to the byte). Without HR_FH_ROUTER: unchanged. */
        const char *rp = mf.has_fh ? getenv("HR_FH_ROUTER") : NULL;
        if (rp && rp[0]) {
            const size_t rbytes = (size_t)mf.fh_n_clusters * P36_N_EMBD * 2u;
            FILE *rf = fopen(rp, "rb");
            uint8_t *rb2 = malloc(rbytes);
            const bool rok = rf && rb2 && fread(rb2, 1, rbytes, rf) == rbytes && fgetc(rf) == EOF &&
                             p36_gpu_bcq_register_fh_router(rb2, mf.fh_n_clusters, P36_N_EMBD);
            if (rf) fclose(rf);
            free(rb2);
            fprintf(stderr, "p36: HR_FH_ROUTER %s: %s\n", rp, rok ? "loaded" : "FAILED (centroids only)");
        }
        fprintf(stderr, "p36: BCQ model loaded: %s (%.2f GiB GPU weights + %.1f MiB raw arena in %.2fs)\n",
                e->model.bcq_model_name,
                (double)total_gpu_bytes / 1073741824.0,
                (double)e->model.bcq_raw_size / 1048576.0,
                p36_now_sec() - t0);
    }
#endif
    free(mf.tensors);
    return true;
}

static void p36_bcq_model_close(p36_model *m) {
    if (!m || !m->is_bcq) return;
    if (!m->owned) return;
    g_p36_qwen4.mtp_bcq_ready = false;
    if (m->bcq_head_map) {
        munmap((void *)m->bcq_head_map, (size_t)m->bcq_head_size);
        m->bcq_head_map = NULL;
    }
    if (m->bcq_head_fd >= 0) {
        close(m->bcq_head_fd);
        m->bcq_head_fd = -1;
    }
    for (uint64_t i = 0; i < m->n_tensors; i++) {
        free((void *)m->tensors[i].name.ptr);
    }
    free(m->tensors);
    free(m->bcq_raw_arena);
    free(m->bcq_dir);
    free(m->bcq_model_name);
    memset(m, 0, sizeof(*m));
    m->fd = -1;
    m->bcq_head_fd = -1;
}
