#ifndef P36_CHAT_CONTROLS_H
#define P36_CHAT_CONTROLS_H

#include <ctype.h>
#include <stdbool.h>
#include <string.h>

/* In-band controls are standalone words. Do not edit the source a user has
 * asked us to inspect. Recognize quoted strings and Markdown code spans,
 * including backtick/tilde fences. No allocation, no regex, one linear scan.
 * dst, when present, has strlen(src)+1 bytes. Last message wins, OFF wins
 * within a message. The caller still enforces the process-wide --nothink. */
static inline void p36_inline_controls(const char *src, char *dst, bool *thinking, bool allow_on) {
    static const char off[] = "<|think_off|>";
    static const char on[] = "<|think_on|>";
    if (!strstr(src, "<|think_o")) {
        if (dst) strcpy(dst, src);
        return;
    }
    const char *p = src, *start = src;
    bool has_on = false, has_off = false;
    while (*p) {
        const char c = *p;
        if (c == '`' || (c == '~' && !strncmp(p, "~~~", 3))) {
            const char *open = p++;
            while (*p == c) ++p;
            size_t width = (size_t)(p - open);
            while (*p) {
                if (*p != c) { ++p; continue; }
                const char *close = p++;
                while (*p == c) ++p;
                size_t run = (size_t)(p - close);
                if (width >= 3 ? run >= width : run == width) break;
            }
            continue;
        }
        if (c == '"' || (c == '\'' && (p == src || !isalnum((unsigned char)p[-1])))) {
            ++p;
            while (*p && *p != '\n' && *p != '\r') {
                if (*p == c) { ++p; break; }
                if (*p == '\\' && p[1]) ++p;
                ++p;
            }
            continue;
        }
        if (c == '<' && (p == src || isspace((unsigned char)p[-1]))) {
            size_t len = !strncmp(p, off, sizeof(off)-1) ? sizeof(off)-1 :
                         !strncmp(p, on, sizeof(on)-1) ? sizeof(on)-1 : 0;
            if (len && (!p[len] || isspace((unsigned char)p[len]))) {
                if (dst) {
                    memcpy(dst, start, (size_t)(p-start));
                    dst += p-start;
                }
                if (len == sizeof(off)-1) has_off = true;
                else has_on = true;
                p += len;
                start = p;
                continue;
            }
        }
        ++p;
    }
    if (dst) strcpy(dst, start);
    if (thinking) {
        if (has_off) *thinking = false;
        else if (has_on && allow_on) *thinking = true;
    }
}
#endif
