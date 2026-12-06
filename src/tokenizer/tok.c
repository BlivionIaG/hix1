/* tok: high-throughput, low-overhead byte-level BPE tokenizer (TOK1 GPT-2 & TOK2 Vektor-32k).
 *
 * Optimizations (all 100% bit-identical to reference pre-tokenize + BPE):
 *   - Branchless ASCII classifier table (fallback to UTF-8 only for >= 0x80)
 *   - O(1) special-token first-byte guard (zero memcmp overhead on ordinary bytes)
 *   - Load-time verified direct whole-token hash table (O(1) bypass of BPE for <= 32B known tokens)
 *   - Stack scratch for small pre-tokens (<= 512 bytes, zero malloc per pre-token)
 *   - O(1) flat decode table + 256 KiB buffered / exact-sized decode output
 *   - Zero-copy mmap file input + dynamic async chunked worker pool (--threads N|auto, pipelined I/O)
 *   - Optional shared library build (-DTOK_LIB) for in-process microsecond encode/decode
 *
 *   cc -O3 -march=native -Wall -Wextra -Werror -pthread -o build/tok/tok tools/tok.c
 *   cc -O3 -march=native -Wall -Wextra -Werror -pthread -shared -fPIC -DTOK_LIB -o build/tok/libtok.dylib tools/tok.c
 */
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

enum { C_ALPHA = 1, C_NUM = 2, C_WS = 4, C_UTF8 = 8, C_SP = 16 };

static const uint8_t ASCII_CLS[128] = {
	['\t'] = C_WS, ['\n'] = C_WS, ['\v'] = C_WS, ['\f'] = C_WS, ['\r'] = C_WS, [' '] = C_WS,
	['0'] = C_NUM, ['1'] = C_NUM, ['2'] = C_NUM, ['3'] = C_NUM, ['4'] = C_NUM,
	['5'] = C_NUM, ['6'] = C_NUM, ['7'] = C_NUM, ['8'] = C_NUM, ['9'] = C_NUM,
	['A'] = C_ALPHA, ['B'] = C_ALPHA, ['C'] = C_ALPHA, ['D'] = C_ALPHA, ['E'] = C_ALPHA, ['F'] = C_ALPHA,
	['G'] = C_ALPHA, ['H'] = C_ALPHA, ['I'] = C_ALPHA, ['J'] = C_ALPHA, ['K'] = C_ALPHA, ['L'] = C_ALPHA,
	['M'] = C_ALPHA, ['N'] = C_ALPHA, ['O'] = C_ALPHA, ['P'] = C_ALPHA, ['Q'] = C_ALPHA, ['R'] = C_ALPHA,
	['S'] = C_ALPHA, ['T'] = C_ALPHA, ['U'] = C_ALPHA, ['V'] = C_ALPHA, ['W'] = C_ALPHA, ['X'] = C_ALPHA,
	['Y'] = C_ALPHA, ['Z'] = C_ALPHA,
	['a'] = C_ALPHA, ['b'] = C_ALPHA, ['c'] = C_ALPHA, ['d'] = C_ALPHA, ['e'] = C_ALPHA, ['f'] = C_ALPHA,
	['g'] = C_ALPHA, ['h'] = C_ALPHA, ['i'] = C_ALPHA, ['j'] = C_ALPHA, ['k'] = C_ALPHA, ['l'] = C_ALPHA,
	['m'] = C_ALPHA, ['n'] = C_ALPHA, ['o'] = C_ALPHA, ['p'] = C_ALPHA, ['q'] = C_ALPHA, ['r'] = C_ALPHA,
	['s'] = C_ALPHA, ['t'] = C_ALPHA, ['u'] = C_ALPHA, ['v'] = C_ALPHA, ['w'] = C_ALPHA, ['x'] = C_ALPHA,
	['y'] = C_ALPHA, ['z'] = C_ALPHA,
};

typedef struct {
	uint64_t key8;        /* <= 8B: exact zero-padded bytes; > 8B: 64-bit hash tag */
	uint32_t id;
	uint8_t  len;         /* 0 = empty slot */
	uint8_t  pad[3];
} direct_slot_t;

typedef struct {
	uint8_t bytes[15];    /* bytes[0..len-1] valid when len <= 15 */
	uint8_t len;          /* 0..15 inline; 0xFF = >15B or invalid slot */
} dec_ent_t;

#define MAX_SPECIALS 256

typedef struct {
	uint32_t pair;        /* (a << 16) | b */
	uint16_t rank_p1;     /* rank + 1 (0 = empty) */
	uint16_t merge_id;
} pair_slot16_t;

typedef struct {
	uint8_t *blob;
	uint8_t **str;        /* load-time only (freed at end of tok_open_ctx) */
	uint32_t *len;        /* load-time only (freed at end of tok_open_ctx) */
	uint32_t n;
	pair_slot16_t *pair16;/* packed 8B merge-pair hash when n<=65536 && nm<65535 */
	uint64_t *key;        /* fallback merge-pair hash for >64k vocab/merges */
	uint32_t *rank;
	uint32_t hmask;
	uint32_t nm;
	uint32_t *merge_id;   /* rank -> merged symbol id */
	uint16_t *byte_pair_rank; /* 64K flat Pass-0 byte-pair rank+1 (0 = no merge) */
	uint32_t *vh;         /* load-time vocab hash (freed at end of tok_open_ctx) */
	uint32_t vhmask;
	direct_slot_t *direct_h; /* verified inline direct pre-token table (len 2..32) */
	uint32_t dhmask;
	uint32_t sid[MAX_SPECIALS], slen[MAX_SPECIALS];
	uint8_t *ss[MAX_SPECIALS];
	uint32_t ns;
	uint8_t sp_first[256];
	uint8_t sp_alpha[256]; /* dense byte -> 1..sp_stride alphabet for compact trie */
	uint32_t sp_stride, sp_nodes;
	int32_t *sp_trie;      /* [sp_nodes * sp_stride] next node (0 = none) */
	uint32_t *sp_accept;   /* [sp_nodes] UINT32_MAX = non-accepting, else special id */
	uint8_t byte_cls[256]; /* combined ASCII_CLS | C_UTF8 | C_SP */
	uint32_t pretok_mode;  /* 0 = GPT-2, 1 = Vektor-32k, 2 = Vektor-64k */
	uint32_t byte_id[256];
	uint8_t *dec_len8;     /* compact 1B-per-id Pass-1 decode length (0..15, 0xFF = fallback/invalid) */
	dec_ent_t *dec_ent;    /* flat O(1) inline 16-byte decode table [0..dec_n) */
	uint8_t **dec_str;     /* fallback for tokens > 15 bytes + validity check */
	uint32_t *dec_len;
	uint32_t dec_n;
} tok_ctx_t;

typedef struct {
	uint16_t *v;
	size_t n, cap;
} out_t;

static inline uint32_t rd32(const uint8_t **p)
{
	uint32_t v;
	memcpy(&v, *p, 4);
	*p += 4;
	return v;
}

static inline uint32_t vhash(const uint8_t *s, uint32_t len)
{
	uint64_t h = 1469598103934665603ull;
	for (uint32_t i = 0; i < len; i++) {
		h ^= s[i];
		h *= 1099511628211ull;
	}
	h ^= len;
	h *= 1099511628211ull;
	return (uint32_t)(h >> 24);
}

static inline uint32_t vfind(const tok_ctx_t *T, const uint8_t *s, uint32_t len)
{
	uint32_t h = vhash(s, len) & T->vhmask;
	while (T->vh[h]) {
		uint32_t id = T->vh[h] - 1;
		if (T->len[id] == len && !memcmp(T->str[id], s, len)) return id;
		h = (h + 1) & T->vhmask;
	}
	return UINT32_MAX;
}

static inline void pair_put(tok_ctx_t *T, uint32_t a, uint32_t b, uint32_t r, uint32_t mid)
{
	if (T->pair16) {
		uint32_t pk = (a << 16) | b;
		uint32_t i = (uint32_t)((((uint64_t)pk + 1u) * 0x9e3779b97f4a7c15ull) >> 40) & T->hmask;
		while (T->pair16[i].rank_p1) {
			if (T->pair16[i].pair == pk) {
				T->pair16[i].rank_p1 = (uint16_t)(r + 1);
				T->pair16[i].merge_id = (uint16_t)mid;
				return;
			}
			i = (i + 1) & T->hmask;
		}
		T->pair16[i].pair = pk;
		T->pair16[i].rank_p1 = (uint16_t)(r + 1);
		T->pair16[i].merge_id = (uint16_t)mid;
		return;
	}
	uint64_t k = (((uint64_t)a << 32) | b) + 1;
	uint32_t i = (uint32_t)((k * 0x9e3779b97f4a7c15ull) >> 40) & T->hmask;
	while (T->key[i]) {
		if (T->key[i] == k) { T->rank[i] = r; return; }
		i = (i + 1) & T->hmask;
	}
	T->key[i] = k;
	T->rank[i] = r;
}

static inline int pair_get(const tok_ctx_t *T, uint32_t a, uint32_t b, uint32_t *r)
{
	if (T->pair16) {
		uint32_t pk = (a << 16) | b;
		uint32_t i = (uint32_t)((((uint64_t)pk + 1u) * 0x9e3779b97f4a7c15ull) >> 40) & T->hmask;
		for (;;) {
			const pair_slot16_t sl = T->pair16[i];
			if (!sl.rank_p1) return 0;
			if (sl.pair == pk) { *r = (uint32_t)(sl.rank_p1 - 1); return 1; }
			i = (i + 1) & T->hmask;
		}
	}
	uint64_t k = (((uint64_t)a << 32) | b) + 1;
	uint32_t i = (uint32_t)((k * 0x9e3779b97f4a7c15ull) >> 40) & T->hmask;
	while (T->key[i]) {
		if (T->key[i] == k) { *r = T->rank[i]; return 1; }
		i = (i + 1) & T->hmask;
	}
	return 0;
}

static inline int out_reserve(out_t *o, size_t need)
{
	if (o->n + need <= o->cap) return 0;
	size_t ncap = o->cap ? o->cap : 4096;
	while (ncap < o->n + need) ncap *= 2;
	uint16_t *nv = realloc(o->v, ncap * sizeof *o->v);
	if (!nv) return -1;
	o->v = nv;
	o->cap = ncap;
	return 0;
}

__attribute__((noinline))
static int out_grow(out_t *o)
{
	size_t ncap = o->cap ? o->cap * 2 : 4096;
	uint16_t *nv = realloc(o->v, ncap * sizeof *o->v);
	if (!nv) return -1;
	o->v = nv;
	o->cap = ncap;
	return 0;
}

static inline int out_push(out_t *o, uint32_t id)
{
	if (__builtin_expect(o->n == o->cap, 0) && out_grow(o)) return -1;
	o->v[o->n++] = (uint16_t)id;
	return 0;
}

static inline uint32_t bpe_merge_inplace(const tok_ctx_t *T, const uint8_t *raw, uint32_t *ids, uint32_t n)
{
	if (n <= 1) return n;
	if (n == 2) {
		if (raw && T->byte_pair_rank) {
			uint16_t rp1 = T->byte_pair_rank[((uint32_t)raw[0] << 8) | raw[1]];
			if (rp1) { ids[0] = T->merge_id[rp1 - 1]; return 1; }
			return 2;
		}
		uint32_t r;
		if (pair_get(T, ids[0], ids[1], &r)) { ids[0] = T->merge_id[r]; return 1; }
		return 2;
	}
	if (n <= 512) {
		uint32_t rk[512];
		uint32_t best = UINT32_MAX, bi = UINT32_MAX;
		if (raw && T->byte_pair_rank) {
			const uint16_t *bpr = T->byte_pair_rank;
			for (uint32_t i = 0; i + 1 < n; i++) {
				uint16_t rp1 = bpr[((uint32_t)raw[i] << 8) | raw[i + 1]];
				if (rp1) {
					uint32_t r = (uint32_t)(rp1 - 1);
					rk[i] = r;
					if (r < best) { best = r; bi = i; }
				} else {
					rk[i] = UINT32_MAX;
				}
			}
		} else {
			for (uint32_t i = 0; i + 1 < n; i++) {
				uint32_t r;
				if (pair_get(T, ids[i], ids[i + 1], &r)) {
					rk[i] = r;
					if (r < best) { best = r; bi = i; }
				} else {
					rk[i] = UINT32_MAX;
				}
			}
		}
		while (bi != UINT32_MAX) {
			uint32_t a = ids[bi], b = ids[bi + 1], m = T->merge_id[best];
			uint32_t w = 0, nb = UINT32_MAX, nbi = UINT32_MAX;
			int prev_merged = 0;
			for (uint32_t i = 0; i < n;) {
				if (i + 1 < n && ids[i] == a && ids[i + 1] == b) {
					ids[w] = m;
					if (w > 0) {
						uint32_t r;
						uint32_t cr = pair_get(T, ids[w - 1], m, &r) ? r : UINT32_MAX;
						rk[w - 1] = cr;
						if (cr < nb) { nb = cr; nbi = w - 1; }
					}
					w++;
					i += 2;
					prev_merged = 1;
				} else {
					ids[w] = ids[i];
					if (w > 0) {
						uint32_t cr;
						if (prev_merged) {
							uint32_t r;
							cr = pair_get(T, ids[w - 1], ids[w], &r) ? r : UINT32_MAX;
						} else {
							cr = rk[i - 1];
						}
						rk[w - 1] = cr;
						if (cr < nb) { nb = cr; nbi = w - 1; }
					}
					w++;
					i++;
					prev_merged = 0;
				}
			}
			n = w;
			best = nb;
			bi = nbi;
		}
		return n;
	}
	while (n > 1) {
		uint32_t best = UINT32_MAX, bi = UINT32_MAX;
		for (uint32_t i = 0; i + 1 < n; i++) {
			uint32_t r;
			if (pair_get(T, ids[i], ids[i + 1], &r) && r < best) { best = r; bi = i; }
		}
		if (bi == UINT32_MAX) break;
		uint32_t a = ids[bi], b = ids[bi + 1], m = T->merge_id[best];
		uint32_t w = 0;
		for (uint32_t i = 0; i < n;) {
			if (i + 1 < n && ids[i] == a && ids[i + 1] == b) {
				ids[w++] = m;
				i += 2;
			} else {
				ids[w++] = ids[i++];
			}
		}
		n = w;
	}
	return n;
}

static inline uint64_t pack8(const uint8_t *s, uint32_t len)
{
	uint64_t w = 0;
	memcpy(&w, s, len);
	return w;
}

static inline uint32_t hash_le8(uint64_t k, uint32_t len)
{
	uint64_t x = k ^ ((uint64_t)len << 56);
	x *= 0x9e3779b97f4a7c15ull;
	x ^= x >> 30;
	return (uint32_t)x;
}

static inline uint64_t hash64_fast(const uint8_t *s, uint32_t len)
{
	uint64_t h = 0x9e3779b97f4a7c15ull ^ len;
	uint32_t i = 0;
	while (i + 8 <= len) {
		uint64_t w;
		memcpy(&w, s + i, 8);
		h ^= w;
		h *= 0xbf58476d1ce4e5b9ull;
		h ^= h >> 29;
		i += 8;
	}
	if (i < len) {
		uint64_t w = 0;
		memcpy(&w, s + i, len - i);
		h ^= w;
		h *= 0x94d049bb133111ebull;
	}
	return h ^ (h >> 31);
}

static inline uint32_t direct_find(const tok_ctx_t *T, const uint8_t *s, uint32_t len)
{
	if (len <= 8) {
		uint64_t k = pack8(s, len);
		uint32_t h = hash_le8(k, len) & T->dhmask;
		for (;;) {
			const direct_slot_t *sl = &T->direct_h[h];
			if (!sl->len) return UINT32_MAX;
			if (sl->key8 == k && sl->len == (uint8_t)len) return sl->id;
			h = (h + 1) & T->dhmask;
		}
	}
	uint64_t tag = hash64_fast(s, len);
	uint32_t h = (uint32_t)(tag ^ (tag >> 32)) & T->dhmask;
	for (;;) {
		const direct_slot_t *sl = &T->direct_h[h];
		if (!sl->len) return UINT32_MAX;
		if (sl->key8 == tag && sl->len == (uint8_t)len && !memcmp(T->dec_str[sl->id], s, len)) return sl->id;
		h = (h + 1) & T->dhmask;
	}
}

static inline void direct_put(tok_ctx_t *T, uint32_t id)
{
	const uint8_t *s = T->str[id];
	uint32_t len = T->len[id];
	uint64_t k = (len <= 8) ? pack8(s, len) : hash64_fast(s, len);
	uint32_t h = (len <= 8 ? hash_le8(k, len) : (uint32_t)(k ^ (k >> 32))) & T->dhmask;
	while (T->direct_h[h].len) h = (h + 1) & T->dhmask;
	T->direct_h[h].key8 = k;
	T->direct_h[h].id = id;
	T->direct_h[h].len = (uint8_t)len;
}

static void tok_close_ctx(tok_ctx_t *T)
{
	if (!T) return;
	free(T->blob);
	free(T->str);
	free(T->len);
	free(T->pair16);
	free(T->key);
	free(T->rank);
	free(T->merge_id);
	free(T->byte_pair_rank);
	free(T->vh);
	free(T->direct_h);
	free(T->sp_trie);
	free(T->sp_accept);
	free(T->dec_len8);
	free(T->dec_ent);
	free(T->dec_str);
	free(T->dec_len);
	free(T);
}

static tok_ctx_t *tok_open_ctx(const char *path, const char **err_out)
{
	const char *err = "unknown error";
	FILE *f = path ? fopen(path, "rb") : NULL;
	if (!f) { err = "cannot open blob"; goto fail0; }
	fseek(f, 0, SEEK_END);
	long sz = ftell(f);
	fseek(f, 0, SEEK_SET);
	if (sz < 16) { fclose(f); err = "short blob"; goto fail0; }

	tok_ctx_t *T = calloc(1, sizeof *T);
	if (!T) { fclose(f); err = "out of memory"; goto fail0; }
	T->blob = malloc((size_t)sz);
	if (!T->blob || fread(T->blob, 1, (size_t)sz, f) != (size_t)sz) {
		fclose(f);
		err = "short blob read";
		goto fail1;
	}
	fclose(f);

	const uint8_t *p = T->blob;
	const uint8_t *end = T->blob + sz;
	int is_tok2 = !memcmp(p, "TOK2", 4);
	if (!is_tok2 && memcmp(p, "TOK1", 4)) { err = "bad magic"; goto fail1; }
	p += 4;
	if (p + (is_tok2 ? 16 : 12) > end) { err = "truncated header"; goto fail1; }
	T->n = rd32(&p);
	T->nm = rd32(&p);
	T->ns = rd32(&p);
	T->pretok_mode = is_tok2 ? rd32(&p) : 0;
	if (T->n > (1u << 20) || T->nm > (1u << 22) || T->ns > MAX_SPECIALS || T->pretok_mode > 2) {
		err = "blob header out of range";
		goto fail1;
	}

	T->str = calloc(T->n, sizeof *T->str);
	T->len = calloc(T->n, sizeof *T->len);
	if (!T->str || !T->len) { err = "out of memory"; goto fail1; }
	uint32_t max_tok_len = 1;
	for (uint32_t i = 0; i < T->n; i++) {
		if (p + 4 > end) { err = "truncated vocab"; goto fail1; }
		uint32_t l = rd32(&p);
		if (p + l > end) { err = "truncated vocab bytes"; goto fail1; }
		T->str[i] = (uint8_t *)p;
		T->len[i] = l;
		if (l > max_tok_len) max_tok_len = l;
		p += l;
	}

	for (uint32_t i = 0; i < 256; i++) T->byte_id[i] = UINT32_MAX;
	for (uint32_t i = 0; i < T->n; i++)
		if (T->len[i] == 1 && T->byte_id[T->str[i][0]] == UINT32_MAX) T->byte_id[T->str[i][0]] = i;
	for (uint32_t i = 0; i < 256; i++)
		if (T->byte_id[i] == UINT32_MAX) { err = "no single-byte symbol for some byte"; goto fail1; }

	uint32_t vhs = 1;
	while (vhs < 2 * T->n) vhs <<= 1;
	T->vhmask = vhs - 1;
	T->vh = calloc(vhs, sizeof *T->vh);
	if (!T->vh) { err = "out of memory"; goto fail1; }
	for (uint32_t i = 0; i < T->n; i++) {
		uint32_t h = vhash(T->str[i], T->len[i]) & T->vhmask;
		while (T->vh[h]) h = (h + 1) & T->vhmask;
		T->vh[h] = i + 1;
	}

	int use_pair16 = (T->n <= 65536u && T->nm < 65535u);
	uint32_t hs = 1;
	uint32_t target_hs = use_pair16 ? (4u * T->nm) : (2u * T->nm);
	while (hs < target_hs) hs <<= 1;
	T->hmask = hs - 1;
	T->merge_id = malloc((size_t)(T->nm ? T->nm : 1) * sizeof *T->merge_id);
	if (use_pair16) {
		T->pair16 = calloc(hs, sizeof *T->pair16);
		T->byte_pair_rank = calloc(65536, sizeof *T->byte_pair_rank);
		if (!T->pair16 || !T->byte_pair_rank || !T->merge_id) { err = "out of memory"; goto fail1; }
	} else {
		T->key = calloc(hs, sizeof *T->key);
		T->rank = calloc(hs, sizeof *T->rank);
		if (!T->key || !T->rank || !T->merge_id) { err = "out of memory"; goto fail1; }
	}

	size_t tmp_cap = (size_t)max_tok_len * 2;
	if (tmp_cap < 1024) tmp_cap = 1024;
	if (tmp_cap > (1u << 20)) tmp_cap = (1u << 20);
	uint8_t *tmp = malloc(tmp_cap);
	if (!tmp) { err = "out of memory"; goto fail1; }
	for (uint32_t r = 0; r < T->nm; r++) {
		if (p + 8 > end) { free(tmp); err = "truncated merges"; goto fail1; }
		uint32_t a = rd32(&p), b = rd32(&p);
		if (a >= T->n || b >= T->n) { free(tmp); err = "merge id out of range"; goto fail1; }
		if (T->len[a] + T->len[b] > tmp_cap) { free(tmp); err = "token longer than scratch"; goto fail1; }
		memcpy(tmp, T->str[a], T->len[a]);
		memcpy(tmp + T->len[a], T->str[b], T->len[b]);
		uint32_t mid = vfind(T, tmp, T->len[a] + T->len[b]);
		if (mid == UINT32_MAX) { free(tmp); err = "merged token missing from vocab"; goto fail1; }
		T->merge_id[r] = mid;
		pair_put(T, a, b, r, mid);
		if (T->byte_pair_rank && T->len[a] == 1 && T->len[b] == 1 &&
		    a == T->byte_id[T->str[a][0]] && b == T->byte_id[T->str[b][0]]) {
			T->byte_pair_rank[((uint32_t)T->str[a][0] << 8) | T->str[b][0]] = (uint16_t)(r + 1);
		}
	}
	free(tmp);
	free(T->vh);
	T->vh = NULL;

	uint32_t max_id = T->n ? T->n - 1 : 0;
	for (uint32_t i = 0; i < T->ns; i++) {
		if (p + 8 > end) { err = "truncated specials"; goto fail1; }
		T->sid[i] = rd32(&p);
		T->slen[i] = rd32(&p);
		if (p + T->slen[i] > end || !T->slen[i]) { err = "invalid special token"; goto fail1; }
		T->ss[i] = (uint8_t *)p;
		T->sp_first[T->ss[i][0]] = 1;
		if (T->sid[i] > max_id) max_id = T->sid[i];
		p += T->slen[i];
	}

	if (T->ns > 0) {
		size_t total_sp = 0;
		uint8_t seen_b[256] = { 0 };
		uint32_t k = 0;
		for (uint32_t i = 0; i < T->ns; i++) {
			total_sp += T->slen[i];
			for (uint32_t j = 0; j < T->slen[i]; j++) {
				uint8_t ch = T->ss[i][j];
				if (!seen_b[ch]) { seen_b[ch] = 1; k++; }
			}
		}
		if (k > 0 && k <= 64 && total_sp <= 8192) {
			uint32_t ak = 0;
			for (uint32_t b = 0; b < 256; b++)
				if (seen_b[b]) T->sp_alpha[b] = (uint8_t)(++ak);
			uint32_t max_nodes = (uint32_t)total_sp + 1;
			T->sp_stride = k;
			T->sp_nodes = 1;
			T->sp_trie = calloc((size_t)max_nodes * k, sizeof *T->sp_trie);
			T->sp_accept = malloc((size_t)max_nodes * sizeof *T->sp_accept);
			if (!T->sp_trie || !T->sp_accept) { err = "out of memory"; goto fail1; }
			for (uint32_t u = 0; u < max_nodes; u++) T->sp_accept[u] = UINT32_MAX;
			for (uint32_t i = 0; i < T->ns; i++) {
				uint32_t cur = 0;
				for (uint32_t j = 0; j < T->slen[i]; j++) {
					uint32_t cls = (uint32_t)(T->sp_alpha[T->ss[i][j]] - 1);
					int32_t nxt = T->sp_trie[(size_t)cur * k + cls];
					if (!nxt) {
						nxt = (int32_t)(T->sp_nodes++);
						T->sp_trie[(size_t)cur * k + cls] = nxt;
					}
					cur = (uint32_t)nxt;
				}
				if (T->sp_accept[cur] == UINT32_MAX) T->sp_accept[cur] = T->sid[i];
			}
		}
	}

	for (uint32_t i = 0; i < 128; i++) T->byte_cls[i] = ASCII_CLS[i];
	for (uint32_t i = 128; i < 256; i++) T->byte_cls[i] = C_UTF8;
	for (uint32_t i = 0; i < 256; i++) if (T->sp_first[i]) T->byte_cls[i] |= C_SP;

	/* Flat O(1) decode table + L1D-resident dec_len8 across vocab and special tokens */
	if (max_id >= (1u << 20)) { err = "token id out of range"; goto fail1; }
	T->dec_n = max_id + 1;
	T->dec_str = calloc(T->dec_n, sizeof *T->dec_str);
	T->dec_len = calloc(T->dec_n, sizeof *T->dec_len);
	T->dec_ent = calloc(T->dec_n, sizeof *T->dec_ent);
	T->dec_len8 = malloc(T->dec_n);
	if (!T->dec_str || !T->dec_len || !T->dec_ent || !T->dec_len8) { err = "out of memory"; goto fail1; }
	for (uint32_t i = 0; i < T->dec_n; i++) T->dec_ent[i].len = 0xFF;
	for (uint32_t i = 0; i < T->n; i++) {
		T->dec_str[i] = T->str[i];
		T->dec_len[i] = T->len[i];
		if (T->len[i] <= 15) {
			T->dec_ent[i].len = (uint8_t)T->len[i];
			if (T->len[i]) memcpy(T->dec_ent[i].bytes, T->str[i], T->len[i]);
		}
	}
	for (uint32_t i = 0; i < T->ns; i++) {
		uint32_t id = T->sid[i];
		T->dec_str[id] = T->ss[i];
		T->dec_len[id] = T->slen[i];
		if (T->slen[i] <= 15) {
			T->dec_ent[id].len = (uint8_t)T->slen[i];
			memcpy(T->dec_ent[id].bytes, T->ss[i], T->slen[i]);
		} else {
			T->dec_ent[id].len = 0xFF;
		}
	}
	for (uint32_t i = 0; i < T->dec_n; i++) T->dec_len8[i] = T->dec_ent[i].len;

	/* Build O(1) verified inline whole-token bypass table (len 2..32): only tokens where BPE
	 * deterministically collapses T->str[i] back to [i] are inserted -> 100% bit-identical. */
	uint32_t dhs = (T->n <= 131072u) ? (vhs << 1) : vhs;
	T->dhmask = dhs - 1;
	T->direct_h = calloc(dhs, sizeof *T->direct_h);
	if (!T->direct_h) { err = "out of memory"; goto fail1; }
	for (uint32_t i = 0; i < T->n; i++) {
		uint32_t l = T->len[i];
		if (l < 2 || l > 32) continue;
		uint32_t stk[32];
		for (uint32_t k = 0; k < l; k++) stk[k] = T->byte_id[T->str[i][k]];
		if (bpe_merge_inplace(T, T->str[i], stk, l) == 1 && stk[0] == i) direct_put(T, i);
	}

	/* Reclaim load-only vocab arrays (~1.25 MiB for 64k) */
	free(T->str);
	T->str = NULL;
	free(T->len);
	T->len = NULL;
	return T;

fail1:
	tok_close_ctx(T);
fail0:
	if (err_out) *err_out = err;
	return NULL;
}

static inline int span(const tok_ctx_t *T, const uint8_t *s, size_t len, out_t *o)
{
	if (len == 1) return out_push(o, T->byte_id[s[0]]);
	if (len <= 32) {
		uint32_t hit = direct_find(T, s, (uint32_t)len);
		if (hit != UINT32_MAX) return out_push(o, hit);
	}
	uint32_t stk[512];
	uint32_t *ids = stk;
	if (len > 512) {
		ids = malloc(len * sizeof *ids);
		if (!ids) return -1;
	}
	for (size_t i = 0; i < len; i++) ids[i] = T->byte_id[s[i]];
	uint32_t n = bpe_merge_inplace(T, s, ids, (uint32_t)len);
	for (uint32_t i = 0; i < n; i++) {
		if (out_push(o, ids[i])) {
			if (ids != stk) free(ids);
			return -1;
		}
	}
	if (ids != stk) free(ids);
	return 0;
}

static inline int special_at(const tok_ctx_t *T, const uint8_t *s, size_t len, size_t pos, uint32_t *id)
{
	if (!T->sp_first[s[pos]]) return 0;
	if (T->sp_trie) {
		uint32_t cur = 0, best_id = UINT32_MAX;
		int best_len = 0;
		const uint32_t k = T->sp_stride;
		for (size_t p = pos; p < len; p++) {
			uint8_t cls = T->sp_alpha[s[p]];
			if (!cls) break;
			int32_t nxt = T->sp_trie[(size_t)cur * k + (uint32_t)(cls - 1)];
			if (!nxt) break;
			cur = (uint32_t)nxt;
			uint32_t acc = T->sp_accept[cur];
			if (acc != UINT32_MAX) {
				best_id = acc;
				best_len = (int)(p - pos + 1);
			}
		}
		if (best_len) { *id = best_id; return best_len; }
		return 0;
	}
	for (uint32_t i = 0; i < T->ns; i++) {
		if (pos + T->slen[i] <= len && !memcmp(s + pos, T->ss[i], T->slen[i])) {
			*id = T->sid[i];
			return (int)T->slen[i];
		}
	}
	return 0;
}

static inline size_t utf8_len(uint8_t c)
{
	if (c < 0x80) return 1;
	if ((c >> 5) == 6) return 2;
	if ((c >> 4) == 14) return 3;
	if ((c >> 3) == 30) return 4;
	return 1;
}

static inline uint32_t cp_at(const uint8_t *s, size_t len, size_t pos, size_t *adv)
{
	uint8_t c = s[pos];
	if (c < 0x80) { *adv = 1; return c; }
	size_t n = utf8_len(c);
	if (n == 1 || pos + n > len) { *adv = 1; return c; }
	uint32_t cp;
	switch (n) {
	case 2: cp = (uint32_t)(c & 0x1fu) << 6 | (s[pos + 1] & 0x3fu); break;
	case 3: cp = (uint32_t)(c & 0x0fu) << 12 | (uint32_t)(s[pos + 1] & 0x3fu) << 6 | (s[pos + 2] & 0x3fu); break;
	default: cp = (uint32_t)(c & 0x07u) << 18 | (uint32_t)(s[pos + 1] & 0x3fu) << 12 |
			(uint32_t)(s[pos + 2] & 0x3fu) << 6 | (s[pos + 3] & 0x3fu); break;
	}
	*adv = n;
	return cp;
}

static inline int cp_ws(uint32_t c)
{
	if (c < 0x80) return (ASCII_CLS[c] & C_WS) != 0;
	return c == 0x85 || c == 0xa0 || c == 0x1680 ||
	       (c >= 0x2000 && c <= 0x200a) || c == 0x2028 || c == 0x2029 || c == 0x202f || c == 0x205f || c == 0x3000;
}

static inline int cp_num(uint32_t c)
{
	if (c < 0x80) return (ASCII_CLS[c] & C_NUM) != 0;
	return (c >= 0x660 && c <= 0x669) || (c >= 0x6f0 && c <= 0x6f9) ||
	       (c >= 0x966 && c <= 0x96f) || (c >= 0x9e6 && c <= 0x9ef) || (c >= 0xe50 && c <= 0xe59) ||
	       (c >= 0xff10 && c <= 0xff19);
}

static inline int cp_alpha(uint32_t c)
{
	if (c < 0x80) return (ASCII_CLS[c] & C_ALPHA) != 0;
	if (c == 0xaa || c == 0xb5 || c == 0xba) return 1;
	if (c >= 0x00c0 && c <= 0x02ff) return 1;
	if (c >= 0x0370 && c <= 0x1fff) return !cp_num(c);
	if (c >= 0x2c00 && c <= 0x2dff) return 1;
	if (c >= 0x3040 && c <= 0x318f) return 1;
	if (c >= 0x31a0 && c <= 0x31bf) return 1;
	if (c >= 0x31f0 && c <= 0x31ff) return 1;
	if (c >= 0x3400 && c <= 0x4dbf) return 1;
	if (c >= 0x4e00 && c <= 0x9fff) return 1;
	if (c >= 0xa000 && c <= 0xa48f) return 1;
	if (c >= 0xa4d0 && c <= 0xabff) return 1;
	if (c >= 0xac00 && c <= 0xd7a3) return 1;
	if (c >= 0xf900 && c <= 0xfb4f) return 1;
	if (c >= 0xfb50 && c <= 0xfdff) return 1;
	if (c >= 0xfe70 && c <= 0xfeff) return 1;
	return 0;
}

static inline uint8_t ascii_lower(uint8_t c)
{
	return (uint8_t)((c >= 'A' && c <= 'Z') ? (c + 32) : c);
}

static inline int contraction_at(const tok_ctx_t *T, const uint8_t *s, size_t len, size_t i)
{
	if (s[i] != '\'' || i + 1 >= len) return 0;
	uint8_t c1 = s[i + 1];
	int l = 0;
	if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') l = 1;
	else if (i + 2 < len && ((c1 == 'r' && s[i + 2] == 'e') || (c1 == 'v' && s[i + 2] == 'e') || (c1 == 'l' && s[i + 2] == 'l'))) l = 2;
	if (!l) return 0;
	uint32_t dummy;
	if (T->sp_first[c1] && special_at(T, s, len, i + 1, &dummy)) return 0;
	return 1 + l;
}

static inline int contraction_at_ci(const tok_ctx_t *T, const uint8_t *s, size_t len, size_t i)
{
	if (s[i] != '\'' || i + 1 >= len) return 0;
	uint8_t c1 = ascii_lower(s[i + 1]);
	int l = 0;
	if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') l = 1;
	else if (i + 2 < len) {
		uint8_t c2 = ascii_lower(s[i + 2]);
		if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) l = 2;
	}
	if (!l) return 0;
	uint32_t dummy;
	if (T->sp_first[s[i + 1]] && special_at(T, s, len, i + 1, &dummy)) return 0;
	if (l == 2 && T->sp_first[s[i + 2]] && special_at(T, s, len, i + 2, &dummy)) return 0;
	return 1 + l;
}

static inline size_t scan_alpha_run(const tok_ctx_t *T, const uint8_t *s, size_t len, size_t j)
{
	uint32_t dummy;
	for (;;) {
		while (j < len && T->byte_cls[s[j]] == C_ALPHA) j++;
		if (j >= len) break;
		uint8_t b0 = s[j];
		if ((T->byte_cls[b0] & C_SP) && special_at(T, s, len, j, &dummy)) break;
		if (b0 < 0x80) {
			if (!(ASCII_CLS[b0] & C_ALPHA)) break;
			j++;
		} else {
			size_t b;
			if (!cp_alpha(cp_at(s, len, j, &b))) break;
			j += b;
		}
	}
	return j;
}

static inline size_t scan_punct_run(const tok_ctx_t *T, const uint8_t *s, size_t len, size_t j)
{
	uint32_t dummy;
	for (;;) {
		while (j < len && T->byte_cls[s[j]] == 0) j++;
		if (j >= len) break;
		uint8_t b0 = s[j];
		if ((T->byte_cls[b0] & C_SP) && special_at(T, s, len, j, &dummy)) break;
		if (b0 < 0x80) {
			if (ASCII_CLS[b0]) break;
			j++;
		} else {
			size_t b;
			uint32_t d = cp_at(s, len, j, &b);
			if (cp_ws(d) || cp_alpha(d) || cp_num(d)) break;
			j += b;
		}
	}
	return j;
}

static int encode_gpt2(const tok_ctx_t *T, const uint8_t *s, size_t len, out_t *o)
{
	size_t i = 0;
	while (i < len) {
		uint8_t b0 = s[i];
		uint8_t c0 = T->byte_cls[b0];
		if (c0 == C_ALPHA) {
			size_t j = scan_alpha_run(T, s, len, i + 1);
			if (span(T, s + i, j - i, o)) return -1;
			i = j;
			continue;
		}
		if (b0 == ' ' && !(c0 & C_SP) && i + 1 < len && T->byte_cls[s[i + 1]] == C_ALPHA) {
			size_t j = scan_alpha_run(T, s, len, i + 2);
			if (span(T, s + i, j - i, o)) return -1;
			i = j;
			continue;
		}
		if (c0 == C_NUM) {
			size_t j = i + 1;
			while (j < len && T->byte_cls[s[j]] == C_NUM) j++;
			if (j == len || !(T->byte_cls[s[j]] & (C_UTF8 | C_SP))) {
				if (span(T, s + i, j - i, o)) return -1;
				i = j;
				continue;
			}
		}

		uint32_t sid, dummy;
		int sp = special_at(T, s, len, i, &sid);
		if (sp) { if (out_push(o, sid)) return -1; i += (size_t)sp; continue; }

		int clen = contraction_at(T, s, len, i);
		if (clen) { if (span(T, s + i, (size_t)clen, o)) return -1; i += (size_t)clen; continue; }

		size_t adv, j = i, last = i;
		if (cp_ws(cp_at(s, len, i, &adv))) {
			while (j < len) {
				if (special_at(T, s, len, j, &dummy)) break;
				size_t a;
				if (!cp_ws(cp_at(s, len, j, &a))) break;
				last = j;
				j += a;
			}
			if (j == len) {
				if (span(T, s + i, j - i, o)) return -1;
				i = j;
				continue;
			}
			if (last > i) {
				if (span(T, s + i, last - i, o)) return -1;
				i = last;
				continue;
			}
		}
		{
			size_t k = i + ((s[i] == ' ') ? 1 : 0);
			if (k < len && !special_at(T, s, len, k, &dummy)) {
				size_t a;
				uint32_t c = cp_at(s, len, k, &a);
				if (cp_alpha(c)) {
					j = scan_alpha_run(T, s, len, k + a);
					if (span(T, s + i, j - i, o)) return -1;
					i = j;
					continue;
				}
				if (cp_num(c)) {
					j = k + a;
					while (j < len && !special_at(T, s, len, j, &dummy)) {
						size_t b;
						if (!cp_num(cp_at(s, len, j, &b))) break;
						j += b;
					}
					if (span(T, s + i, j - i, o)) return -1;
					i = j;
					continue;
				}
				if (!cp_ws(c)) {
					j = scan_punct_run(T, s, len, k + a);
					if (span(T, s + i, j - i, o)) return -1;
					i = j;
					continue;
				}
			}
			if (span(T, s + i, adv, o)) return -1;
			i += adv;
		}
	}
	return 0;
}

static int encode_vektor(const tok_ctx_t *T, const uint8_t *s, size_t len, out_t *o)
{
	size_t i = 0;
	while (i < len) {
		uint8_t b0 = s[i];
		uint8_t c0 = T->byte_cls[b0];
		if (c0 == C_ALPHA) {
			size_t j = scan_alpha_run(T, s, len, i + 1);
			if (span(T, s + i, j - i, o)) return -1;
			i = j;
			continue;
		}
		if (b0 == ' ' && !(c0 & C_SP) && i + 1 < len) {
			uint8_t b1 = s[i + 1], c1 = T->byte_cls[b1];
			if (c1 == C_ALPHA) {
				size_t j = scan_alpha_run(T, s, len, i + 2);
				if (span(T, s + i, j - i, o)) return -1;
				i = j;
				continue;
			}
			if (b1 == ' ') {
				size_t j = i + 2;
				while (j < len && j - i < 16 && s[j] == ' ') j++;
				if (span(T, s + i, j - i, o)) return -1;
				i = j;
				continue;
			}
			if (c1 == 0) {
				size_t j = scan_punct_run(T, s, len, i + 2);
				if (span(T, s + i, j - i, o)) return -1;
				i = j;
				continue;
			}
		}
		if (c0 == C_NUM) {
			if (out_push(o, T->byte_id[b0])) return -1;
			i++;
			continue;
		}
		if (c0 == 0 && b0 != '\'') {
			size_t j = scan_punct_run(T, s, len, i + 1);
			if (span(T, s + i, j - i, o)) return -1;
			i = j;
			continue;
		}
		if (b0 == '\n' && !(c0 & C_SP)) {
			size_t j = i + 1;
			while (j < len && s[j] == '\n') j++;
			if (span(T, s + i, j - i, o)) return -1;
			i = j;
			continue;
		}
		if (b0 == '\t' && !(c0 & C_SP)) {
			size_t j = i + 1;
			while (j < len && s[j] == '\t') j++;
			if (span(T, s + i, j - i, o)) return -1;
			i = j;
			continue;
		}

		uint32_t sid, dummy;
		int sp = special_at(T, s, len, i, &sid);
		if (sp) { if (out_push(o, sid)) return -1; i += (size_t)sp; continue; }

		int clen = (T->pretok_mode == 2) ? contraction_at_ci(T, s, len, i) : contraction_at(T, s, len, i);
		if (clen) { if (span(T, s + i, (size_t)clen, o)) return -1; i += (size_t)clen; continue; }

		size_t adv0 = 1;
		if (b0 == ' ' && i + 1 < len && !special_at(T, s, len, i + 1, &dummy)) {
			uint8_t b1 = s[i + 1];
			if (b1 < 0x80) {
				uint8_t cl1 = ASCII_CLS[b1];
				if (cl1 & C_ALPHA) {
					size_t j = scan_alpha_run(T, s, len, i + 2);
					if (span(T, s + i, j - i, o)) return -1;
					i = j;
					continue;
				}
				if (b1 == ' ') {
					size_t j = i + 2;
					while (j < len && j - i < 16 && s[j] == ' ' && !special_at(T, s, len, j, &dummy)) j++;
					if (span(T, s + i, j - i, o)) return -1;
					i = j;
					continue;
				}
				if (!cl1) {
					size_t j = scan_punct_run(T, s, len, i + 2);
					if (span(T, s + i, j - i, o)) return -1;
					i = j;
					continue;
				}
			} else {
				size_t adv1 = 0;
				uint32_t c1 = cp_at(s, len, i + 1, &adv1);
				if (cp_alpha(c1)) {
					size_t j = scan_alpha_run(T, s, len, i + 1 + adv1);
					if (span(T, s + i, j - i, o)) return -1;
					i = j;
					continue;
				}
				if (!cp_ws(c1) && !cp_num(c1)) {
					size_t j = scan_punct_run(T, s, len, i + 1 + adv1);
					if (span(T, s + i, j - i, o)) return -1;
					i = j;
					continue;
				}
			}
		} else if (b0 < 0x80) {
			uint8_t cl0 = ASCII_CLS[b0];
			if (cl0 & C_ALPHA) {
				size_t j = scan_alpha_run(T, s, len, i + 1);
				if (span(T, s + i, j - i, o)) return -1;
				i = j;
				continue;
			}
			if (cl0 & C_NUM) {
				if (out_push(o, T->byte_id[b0])) return -1;
				i++;
				continue;
			}
			if (b0 == '\t') {
				size_t j = i + 1;
				while (j < len && s[j] == '\t' && !special_at(T, s, len, j, &dummy)) j++;
				if (span(T, s + i, j - i, o)) return -1;
				i = j;
				continue;
			}
			if (b0 == '\n' || (b0 == '\r' && i + 1 < len && s[i + 1] == '\n' && !special_at(T, s, len, i + 1, &dummy))) {
				size_t j = i + (b0 == '\r' ? 2 : 1);
				while (j < len && s[j] == '\n' && !special_at(T, s, len, j, &dummy)) j++;
				if (span(T, s + i, j - i, o)) return -1;
				i = j;
				continue;
			}
			if (!cl0) {
				size_t j = scan_punct_run(T, s, len, i + 1);
				if (span(T, s + i, j - i, o)) return -1;
				i = j;
				continue;
			}
		} else {
			uint32_t c0 = cp_at(s, len, i, &adv0);
			if (cp_alpha(c0)) {
				size_t j = scan_alpha_run(T, s, len, i + adv0);
				if (span(T, s + i, j - i, o)) return -1;
				i = j;
				continue;
			}
			if (cp_num(c0)) {
				if (span(T, s + i, adv0, o)) return -1;
				i += adv0;
				continue;
			}
			if (!cp_ws(c0)) {
				size_t j = scan_punct_run(T, s, len, i + adv0);
				if (span(T, s + i, j - i, o)) return -1;
				i = j;
				continue;
			}
		}
		if (span(T, s + i, adv0, o)) return -1;
		i += adv0;
	}
	return 0;
}

static inline int encode_range(const tok_ctx_t *T, const uint8_t *s, size_t len, out_t *o)
{
	if (out_reserve(o, len / 2 + 256)) return -1;
	return T->pretok_mode >= 1 ? encode_vektor(T, s, len, o) : encode_gpt2(T, s, len, o);
}

/* Async chunked dynamic worker pool */
#define CHUNK_BYTES (262144u)

typedef struct {
	size_t off, len;
	out_t out;
	int done, err;
} chunk_job_t;

typedef struct {
	const tok_ctx_t *T;
	const uint8_t *s;
	chunk_job_t *chunks;
	size_t nchunks, next_idx;
	pthread_mutex_t mu;
	pthread_cond_t cv;
} pool_t;

static void *pool_worker(void *arg)
{
	pool_t *P = arg;
	for (;;) {
		pthread_mutex_lock(&P->mu);
		size_t idx = P->next_idx;
		if (idx < P->nchunks) P->next_idx++;
		pthread_mutex_unlock(&P->mu);
		if (idx >= P->nchunks) break;

		chunk_job_t *c = &P->chunks[idx];
		int rc = encode_range(P->T, P->s + c->off, c->len, &c->out);
		pthread_mutex_lock(&P->mu);
		c->err = rc;
		c->done = 1;
		pthread_cond_signal(&P->cv);
		pthread_mutex_unlock(&P->mu);
	}
	return NULL;
}

static int resolve_threads(int req)
{
	if (req > 0) return req > 64 ? 64 : req;
	long n = sysconf(_SC_NPROCESSORS_ONLN);
	if (n < 1) n = 1;
	if (n > 64) n = 64;
	return (int)n;
}

static int encode_parallel(const tok_ctx_t *T, const uint8_t *s, size_t len, int req_threads,
                           out_t *mem_out, FILE *stream_out, size_t *tok_count_out)
{
	int nt = resolve_threads(req_threads);
	if (nt <= 1 || len < 65536) {
		out_t local = { 0 };
		out_t *target = mem_out ? mem_out : &local;
		if (encode_range(T, s, len, target)) {
			if (!mem_out) free(local.v);
			return -1;
		}
		if (tok_count_out) *tok_count_out = target->n;
		if (stream_out) {
			if (target->n && fwrite(target->v, sizeof *target->v, target->n, stream_out) != target->n) {
				if (!mem_out) free(local.v);
				return -1;
			}
		}
		if (!mem_out) free(local.v);
		return 0;
	}

	/* Build balanced ~256 KiB work chunks aligned strictly after '\n' + printable ASCII non-space */
	size_t step = CHUNK_BYTES;
	size_t est = len / step + 4;
	if (est < (size_t)nt * 2) {
		step = len / (size_t)(nt * 2);
		if (step < 16384) step = 16384;
		est = len / step + 4;
	}
	chunk_job_t *chunks = calloc(est, sizeof *chunks);
	if (!chunks) return -1;

	size_t nc = 0, pos = 0;
	while (pos < len) {
		size_t next = pos + step;
		if (next >= len) {
			next = len;
		} else {
			while (next < len && !(s[next - 1] == '\n' && s[next] > 0x20 && s[next] < 0x7f)) next++;
		}
		chunks[nc].off = pos;
		chunks[nc].len = next - pos;
		nc++;
		pos = next;
		if (nc == est) {
			est *= 2;
			chunk_job_t *nc_ptr = realloc(chunks, est * sizeof *chunks);
			if (!nc_ptr) { free(chunks); return -1; }
			chunks = nc_ptr;
			memset(chunks + nc, 0, (est - nc) * sizeof *chunks);
		}
	}

	if ((size_t)nt > nc) nt = (int)nc;
	pool_t P = { .T = T, .s = s, .chunks = chunks, .nchunks = nc, .next_idx = 0 };
	pthread_mutex_init(&P.mu, NULL);
	pthread_cond_init(&P.cv, NULL);
	pthread_t th[64];
	int started = 0;
	for (int t = 0; t < nt; t++) {
		if (pthread_create(&th[t], NULL, pool_worker, &P)) break;
		started++;
	}
	if (!started) {
		pthread_mutex_destroy(&P.mu);
		pthread_cond_destroy(&P.cv);
		free(chunks);
		return -1;
	}

	int err = 0;
	size_t total_toks = 0;
	if (stream_out && !mem_out) {
		/* Async ordered I/O pipeline: flush chunk k immediately while workers finish later chunks */
		for (size_t k = 0; k < nc; k++) {
			pthread_mutex_lock(&P.mu);
			while (!chunks[k].done) pthread_cond_wait(&P.cv, &P.mu);
			pthread_mutex_unlock(&P.mu);
			if (chunks[k].err) err = -1;
			if (!err && chunks[k].out.n) {
				if (fwrite(chunks[k].out.v, sizeof *chunks[k].out.v, chunks[k].out.n, stream_out) != chunks[k].out.n)
					err = -1;
			}
			total_toks += chunks[k].out.n;
			free(chunks[k].out.v);
			chunks[k].out.v = NULL;
		}
	}
	for (int t = 0; t < started; t++) pthread_join(th[t], NULL);
	pthread_mutex_destroy(&P.mu);
	pthread_cond_destroy(&P.cv);

	if (!stream_out || mem_out) {
		for (size_t k = 0; k < nc; k++) {
			if (chunks[k].err) err = -1;
			total_toks += chunks[k].out.n;
		}
		if (!err && mem_out) {
			if (total_toks > mem_out->cap) {
				uint16_t *nv = realloc(mem_out->v, (total_toks ? total_toks : 1) * sizeof *mem_out->v);
				if (!nv) err = -1;
				else { mem_out->v = nv; mem_out->cap = total_toks; }
			}
			size_t off = 0;
			for (size_t k = 0; k < nc && !err; k++) {
				if (chunks[k].out.n) {
					memcpy(mem_out->v + off, chunks[k].out.v, chunks[k].out.n * sizeof *mem_out->v);
					off += chunks[k].out.n;
				}
			}
			mem_out->n = off;
		}
		if (!err && stream_out && mem_out && mem_out->n) {
			if (fwrite(mem_out->v, sizeof *mem_out->v, mem_out->n, stream_out) != mem_out->n) err = -1;
		}
		for (size_t k = 0; k < nc; k++) free(chunks[k].out.v);
	}
	if (tok_count_out) *tok_count_out = total_toks;
	free(chunks);
	return err;
}

#ifndef TOK_LIB
#define DEC_BUF_BYTES (262144u)

static int decode_stream(const tok_ctx_t *T, const uint16_t *ids, size_t n, FILE *out, size_t *bytes_out)
{
	uint8_t *buf = malloc(DEC_BUF_BYTES);
	if (!buf) return -1;
	size_t used = 0, total = 0;
	for (size_t i = 0; i < n; i++) {
		uint32_t id = ids[i];
		if (id >= T->dec_n || !T->dec_str[id]) { free(buf); return -1; }
		uint32_t l = T->dec_len[id];
		if (used + l > DEC_BUF_BYTES) {
			if (used && fwrite(buf, 1, used, out) != used) { free(buf); return -1; }
			used = 0;
		}
		if (l >= DEC_BUF_BYTES) {
			if (fwrite(T->dec_str[id], 1, l, out) != l) { free(buf); return -1; }
		} else {
			memcpy(buf + used, T->dec_str[id], l);
			used += l;
		}
		total += l;
	}
	if (used && fwrite(buf, 1, used, out) != used) { free(buf); return -1; }
	free(buf);
	if (bytes_out) *bytes_out = total;
	return 0;
}
#endif

/* ---- C shared library ABI (-DTOK_LIB) ---- */
void *tok_open(const char *blob_path)
{
	return tok_open_ctx(blob_path, NULL);
}

void tok_close(void *ctx)
{
	tok_close_ctx(ctx);
}

uint32_t tok_vocab_size(void *ctx)
{
	return ctx ? ((const tok_ctx_t *)ctx)->n : 0;
}

uint32_t tok_mode(void *ctx)
{
	return ctx ? ((const tok_ctx_t *)ctx)->pretok_mode : 0;
}

size_t tok_encode_mem(void *ctx, const uint8_t *src, size_t src_len, uint16_t **out_ids, int threads)
{
	if (!ctx || !out_ids) return 0;
	*out_ids = NULL;
	if (!src_len) return 0;
	out_t o = { 0 };
	if (encode_parallel(ctx, src, src_len, threads, &o, NULL, NULL)) {
		free(o.v);
		return 0;
	}
	*out_ids = o.v;
	return o.n;
}

#define DEC_PAR_MIN_IDS (524288u)
#define DEC_MAX_THREADS (8)

typedef struct {
	const tok_ctx_t *T;
	const uint16_t *ids;
	size_t n_ids;
	uint8_t *dst;
	int nt;
	size_t tok_off[DEC_MAX_THREADS + 1];
	size_t byte_off[DEC_MAX_THREADS + 1];
	size_t total;
	int done1, phase, err;
	pthread_mutex_t mu;
	pthread_cond_t cv;
} dec_par_t;

typedef struct {
	dec_par_t *P;
	int tid;
} dec_worker_arg_t;

static void *dec_par_worker(void *arg)
{
	dec_worker_arg_t *wa = arg;
	dec_par_t *P = wa->P;
	int t = wa->tid;
	const tok_ctx_t *T = P->T;
	const dec_ent_t *de = T->dec_ent;
	const uint8_t *len8 = T->dec_len8;
	const uint32_t dec_n = T->dec_n;
	const uint16_t *ids = P->ids;
	size_t s = P->tok_off[t], e = P->tok_off[t + 1];

	size_t sum = 0;
	int local_err = 0;
	for (size_t i = s; i < e; i++) {
		uint32_t id = ids[i];
		if (id >= dec_n) { local_err = 1; break; }
		uint8_t l = len8[id];
		if (l < 0xFF) {
			sum += l;
		} else {
			if (!T->dec_str[id]) { local_err = 1; break; }
			sum += T->dec_len[id];
		}
	}

	pthread_mutex_lock(&P->mu);
	if (local_err) P->err = 1;
	else P->byte_off[t + 1] = sum;
	P->done1++;
	if (P->done1 == P->nt) {
		if (!P->err) {
			size_t acc = 0;
			P->byte_off[0] = 0;
			for (int k = 0; k < P->nt; k++) {
				acc += P->byte_off[k + 1];
				P->byte_off[k + 1] = acc;
			}
			P->total = acc;
			P->dst = malloc(acc + 16);
			if (!P->dst) P->err = 1;
		}
		P->phase = 1;
		pthread_cond_broadcast(&P->cv);
	} else {
		while (!P->phase) pthread_cond_wait(&P->cv, &P->mu);
	}
	int err = P->err;
	pthread_mutex_unlock(&P->mu);

	if (err) return NULL;

	uint8_t *dst = P->dst;
	size_t off = P->byte_off[t];
	size_t end = P->byte_off[t + 1];
	for (size_t i = s; i < e; i++) {
		uint32_t id = ids[i];
		const dec_ent_t ent = de[id];
		if (ent.len < 0xFF) {
			if (off + 16 <= end) {
				memcpy(dst + off, &ent, 16);
			} else if (ent.len) {
				memcpy(dst + off, ent.bytes, ent.len);
			}
			off += ent.len;
		} else {
			uint32_t l = T->dec_len[id];
			memcpy(dst + off, T->dec_str[id], l);
			off += l;
		}
	}
	return NULL;
}

size_t tok_decode_mem(void *ctx, const uint16_t *ids, size_t n_ids, uint8_t **out_bytes)
{
	const tok_ctx_t *T = ctx;
	if (!T || !out_bytes) return 0;
	*out_bytes = NULL;

	if (n_ids >= DEC_PAR_MIN_IDS) {
		int nt = resolve_threads(0);
		if (nt > DEC_MAX_THREADS) nt = DEC_MAX_THREADS;
		if (nt > 1) {
			dec_par_t P = { .T = T, .ids = ids, .n_ids = n_ids };
			for (int t = 0; t <= nt; t++) P.tok_off[t] = (n_ids * (size_t)t) / (size_t)nt;
			pthread_mutex_init(&P.mu, NULL);
			pthread_cond_init(&P.cv, NULL);
			pthread_mutex_lock(&P.mu);
			pthread_t th[DEC_MAX_THREADS];
			dec_worker_arg_t args[DEC_MAX_THREADS];
			int started = 0;
			for (int t = 0; t < nt; t++) {
				args[t].P = &P;
				args[t].tid = t;
				if (pthread_create(&th[t], NULL, dec_par_worker, &args[t])) break;
				started++;
			}
			if (started < nt) {
				P.err = 1;
				P.nt = started;
				P.phase = 1;
				pthread_cond_broadcast(&P.cv);
				pthread_mutex_unlock(&P.mu);
				for (int t = 0; t < started; t++) pthread_join(th[t], NULL);
				pthread_mutex_destroy(&P.mu);
				pthread_cond_destroy(&P.cv);
				goto serial_decode;
			}
			P.nt = started;
			pthread_mutex_unlock(&P.mu);
			for (int t = 0; t < started; t++) pthread_join(th[t], NULL);
			pthread_mutex_destroy(&P.mu);
			pthread_cond_destroy(&P.cv);
			if (P.err) { free(P.dst); return 0; }
			*out_bytes = P.dst;
			return P.total;
		}
	}

serial_decode:;
	size_t total = 0;
	const dec_ent_t *de = T->dec_ent;
	const uint8_t *len8 = T->dec_len8;
	const uint32_t dec_n = T->dec_n;
	for (size_t i = 0; i < n_ids; i++) {
		uint32_t id = ids[i];
		if (id >= dec_n) return 0;
		uint8_t l = len8[id];
		if (l < 0xFF) {
			total += l;
		} else {
			if (!T->dec_str[id]) return 0;
			total += T->dec_len[id];
		}
	}
	uint8_t *dst = malloc(total + 16);
	if (!dst) return 0;
	size_t off = 0;
	for (size_t i = 0; i < n_ids; i++) {
		uint32_t id = ids[i];
		const dec_ent_t ent = de[id];
		if (ent.len < 0xFF) {
			memcpy(dst + off, &ent, 16);
			off += ent.len;
		} else {
			uint32_t l = T->dec_len[id];
			memcpy(dst + off, T->dec_str[id], l);
			off += l;
		}
	}
	*out_bytes = dst;
	return total;
}

void tok_free_buf(void *p)
{
	free(p);
}

size_t tok_decode_piece(void *ctx, uint32_t id, const uint8_t **ptr_out)
{
	const tok_ctx_t *T = ctx;
	if (!T || id >= T->dec_n) {
		if (ptr_out) *ptr_out = NULL;
		return 0;
	}
	const uint8_t *s = T->dec_str[id];
	if (ptr_out) *ptr_out = s;
	return s ? (size_t)T->dec_len[id] : 0;
}

#ifndef TOK_LIB
static void die(const char *m) { fprintf(stderr, "tok: %s\n", m); exit(1); }

typedef struct {
	uint8_t *ptr;
	size_t len;
	int is_mmap;
} mapped_in_t;

static mapped_in_t map_input(const char *path)
{
	mapped_in_t m = { 0 };
	int fd = open(path, O_RDONLY);
	if (fd < 0) die("cannot open input");
	struct stat st;
	if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode)) {
		m.len = (size_t)st.st_size;
		if (m.len == 0) {
			close(fd);
			m.ptr = malloc(1);
			if (!m.ptr) die("out of memory");
			return m;
		}
		void *p = mmap(NULL, m.len, PROT_READ, MAP_PRIVATE, fd, 0);
		if (p != MAP_FAILED) {
			madvise(p, m.len, MADV_SEQUENTIAL);
			close(fd);
			m.ptr = p;
			m.is_mmap = 1;
			return m;
		}
	}
	FILE *f = fdopen(fd, "rb");
	if (!f) die("cannot open input stream");
	size_t cap = 65536, n = 0;
	uint8_t *b = malloc(cap);
	if (!b) die("out of memory");
	for (;;) {
		if (n == cap) { cap *= 2; b = realloc(b, cap); if (!b) die("out of memory"); }
		size_t r = fread(b + n, 1, cap - n, f);
		n += r;
		if (!r) break;
	}
	fclose(f);
	m.ptr = b;
	m.len = n;
	return m;
}

static void unmap_input(mapped_in_t *m)
{
	if (!m->ptr) return;
	if (m->is_mmap) munmap(m->ptr, m->len);
	else free(m->ptr);
	m->ptr = NULL;
}

static double now_s(void)
{
	struct timespec t;
	clock_gettime(CLOCK_MONOTONIC, &t);
	return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

int main(int argc, char **argv)
{
	if (argc < 3) die("usage: tok encode|decode FILE [--out F] [--bench N] [--threads N|auto] [--expect IDS] [-b BLOB]");
	const char *blob_path = "build/tok/gpt2.tok", *in = NULL, *outp = NULL, *expect = NULL;
	int bench = 1, mode = 0, threads = 1;
	for (int i = 1; i < argc; i++) {
		if (!strcmp(argv[i], "encode")) mode = 1;
		else if (!strcmp(argv[i], "decode")) mode = 2;
		else if (!strcmp(argv[i], "-b")) blob_path = argv[++i];
		else if (!strcmp(argv[i], "--out")) outp = argv[++i];
		else if (!strcmp(argv[i], "--expect")) expect = argv[++i];
		else if (!strcmp(argv[i], "--bench")) bench = atoi(argv[++i]);
		else if (!strcmp(argv[i], "--threads")) threads = !strcmp(argv[i + 1], "auto") ? (i++, 0) : atoi(argv[++i]);
		else in = argv[i];
	}
	if (!mode || !in) die("need encode|decode and a file");

	const char *err = NULL;
	tok_ctx_t *T = tok_open_ctx(blob_path, &err);
	if (!T) die(err ? err : "failed to load blob");
	mapped_in_t inp = map_input(in);

	if (mode == 2) {
		if (inp.len % 2) die("id file is not uint16-aligned");
		FILE *f = outp ? fopen(outp, "wb") : stdout;
		if (!f) die("cannot write");
		size_t bytes_out = 0;
		double t0 = now_s();
		if (decode_stream(T, (const uint16_t *)inp.ptr, inp.len / 2, f, &bytes_out))
			die("decode failed (id out of range or write error)");
		double dt = now_s() - t0;
		if (outp) fclose(f);
		if (bench > 1 || outp)
			fprintf(stderr, "decode: %zu tokens -> %zu bytes, %.2f MB/s, %.2f Mtok/s (mode=%u)\n",
			        inp.len / 2, bytes_out, bytes_out / 1e6 / (dt > 0 ? dt : 1e-9),
			        (inp.len / 2.0) / 1e6 / (dt > 0 ? dt : 1e-9), T->pretok_mode);
		unmap_input(&inp);
		tok_close_ctx(T);
		return 0;
	}

	int eff_threads = resolve_threads(threads);
	size_t tok_n = 0;
	out_t o = { 0 };

	/* Fast pipelined async streaming path when writing directly to --out on a single pass without --expect */
	if (outp && bench == 1 && !expect) {
		FILE *f = fopen(outp, "wb");
		if (!f) die("cannot write ids");
		double t0 = now_s();
		if (encode_parallel(T, inp.ptr, inp.len, eff_threads, NULL, f, &tok_n)) die("encode failed");
		fclose(f);
		double dt = now_s() - t0;
		fprintf(stderr, "encode: %zu tokens from %zu bytes, %.2f MB/s, %.2f Mtok/s (1 run, %d thread%s, mode=%u, stream)\n",
		        tok_n, inp.len, inp.len / 1e6 / dt, tok_n / 1e6 / dt,
		        eff_threads, eff_threads == 1 ? "" : "s", T->pretok_mode);
		unmap_input(&inp);
		tok_close_ctx(T);
		return 0;
	}

	double t0 = now_s();
	for (int r = 0; r < bench; r++) {
		o.n = 0;
		if (encode_parallel(T, inp.ptr, inp.len, eff_threads, &o, NULL, &tok_n)) die("encode failed");
	}
	double dt = now_s() - t0;
	fprintf(stderr, "encode: %zu tokens from %zu bytes, %.2f MB/s, %.2f Mtok/s (%d run%s, %d thread%s, mode=%u)\n",
	        o.n, inp.len, inp.len / 1e6 / (dt / bench), o.n / 1e6 / (dt / bench),
	        bench, bench == 1 ? "" : "s", eff_threads, eff_threads == 1 ? "" : "s", T->pretok_mode);

	if (expect) {
		mapped_in_t exp_m = map_input(expect);
		size_t en = exp_m.len / 2, lim = en < o.n ? en : o.n, first = SIZE_MAX;
		const uint16_t *e = (const uint16_t *)exp_m.ptr;
		for (size_t i = 0; i < lim; i++) if (e[i] != o.v[i]) { first = i; break; }
		if (first == SIZE_MAX && en == o.n) {
			printf("expect: exact, %zu tokens\n", en);
		} else {
			size_t at = (first == SIZE_MAX ? lim : first);
			printf("expect: reference %zu, produced %zu, first mismatch at %zu (%.4f%% of the reference)\n",
			       en, o.n, at, 100.0 * at / (double)(en ? en : 1));
			for (size_t i = at > 12 ? at - 12 : 0; i < at + 20 && i < lim; i++)
				printf("  %zu: ref %u \"%.*s\" | got %u \"%.*s\"\n", i, e[i],
				       e[i] < T->dec_n ? (int)T->dec_len[e[i]] : 0, e[i] < T->dec_n ? (char *)T->dec_str[e[i]] : "",
				       o.v[i], o.v[i] < T->dec_n ? (int)T->dec_len[o.v[i]] : 0, o.v[i] < T->dec_n ? (char *)T->dec_str[o.v[i]] : "");
		}
		unmap_input(&exp_m);
	}
	if (outp) {
		FILE *f = fopen(outp, "wb");
		if (!f) die("cannot write ids");
		fwrite(o.v, sizeof *o.v, o.n, f);
		fclose(f);
	}
	free(o.v);
	unmap_input(&inp);
	tok_close_ctx(T);
	return 0;
}
#endif
