#pragma once

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>
#include <cstdio>

// staging buffer size for direct I/O reads, 64MB works well for NVMe drives
#define LLAMA_DIRECT_IO_BUFFER_SIZE (64 * 1024 * 1024)

struct llama_file;
struct llama_mmap;
struct llama_mlock;

using llama_files  = std::vector<std::unique_ptr<llama_file>>;
using llama_mmaps  = std::vector<std::unique_ptr<llama_mmap>>;
using llama_mlocks = std::vector<std::unique_ptr<llama_mlock>>;

struct llama_file {
    llama_file(const char * fname, const char * mode, bool use_direct_io = false);
    llama_file(FILE * file);
    ~llama_file();

    size_t tell() const;
    size_t size() const;

    int file_id() const; // fileno overload

    void seek(size_t offset, int whence) const;

    void read_raw(void * ptr, size_t len);
    void read_raw_unsafe(void * ptr, size_t len);
    void read_aligned_chunk(void * dest, size_t size);
    uint32_t read_u32();

    void write_raw(const void * ptr, size_t len) const;
    void write_u32(uint32_t val) const;

    size_t read_alignment() const;
    bool has_direct_io() const;
private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct llama_mmap {
    // list of [first, last) byte ranges within a file
    using ranges = std::vector<std::pair<size_t, size_t>>;

    llama_mmap(const llama_mmap &) = delete;
    llama_mmap(struct llama_file * file, size_t prefetch = (size_t) -1, bool numa = false,
               const ranges & lazy_ranges = {});
    ~llama_mmap();

    size_t size() const;
    void * addr() const;

    // [TAG_WEIGHT_ARENA_READ] true when this range was made by reading the file into a private
    // anonymous arena rather than mapping it (see llama_set_weights_arena_read). addr() is the
    // arena and the interface is otherwise identical, so every consumer keeps working; what
    // differs is that no file pages exist. llama_model::place_weights_local skips these ranges.
    bool is_arena() const;

    // build the page tables over everything still mapped, and report how many
    // bytes were covered (see llama_mmap::impl::populate)
    size_t populate() const;

    void unmap_fragment(size_t first, size_t last);

    static const bool SUPPORTED;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct llama_mlock {
    llama_mlock();
    ~llama_mlock();

    void init(void * ptr);
    void grow_to(size_t target_size);

    static const bool SUPPORTED;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct llama_memory_range {
    const void * addr;
    size_t size;
};

// [TAG_WEIGHT_NUMA] where the pages of one mapped range actually are, against
// the node the calling thread is running on. Read, not enforced: the kernel
// decides page placement and this only reports what it decided (see
// llama_numa_census). pages_total counts resident pages of the range on any
// node, pages_local those resident on node_exec; both are 0 when the range is
// not mapped here, when the kernel gives no census, or when nothing is resident.
struct llama_numa_placement {
    int64_t  node_exec   = -1;
    uint64_t pages_total = 0;
    uint64_t pages_local = 0;

    double frac_local() const {
        return pages_total ? (double) pages_local / (double) pages_total : 0.0;
    }
};

// census [addr, addr+size) through /proc/self/numa_maps and the executing
// CPU's node (llama_numa_exec_node). All-zero when either is unknowable.
llama_numa_placement llama_numa_census(const void * addr, size_t size);

// NUMA node the calling thread is on, -1 if the host does not say.
int64_t llama_numa_exec_node();

// the same answer, from a cpu -> node table built on first use (the topology of
// a running host is fixed). llama_numa_exec_node walks /sys with an open per
// node, which is fine once at construction and not fine between requests.
int64_t llama_numa_exec_node_cached();

// [TAG_WEIGHT_NUMA] a private, anonymous buffer range: no file behind it, so
// its pages are allocated on first touch by whoever writes them. Used to hold
// a copy of weight bytes whose file mapping sits on the far node; see
// llama_model::place_weights_local. Nothing here binds a page to a node --
// that is first-touch semantics, which is the whole point.
struct llama_local_arena {
    llama_local_arena() = default;
    llama_local_arena(const llama_local_arena &) = delete;
    llama_local_arena & operator=(const llama_local_arena &) = delete;

    ~llama_local_arena();

    // MAP_PRIVATE|MAP_ANONYMOUS; false (and nothing allocated) if the host
    // refuses. An existing arena is released first.
    bool alloc(size_t size);

    void * addr() const { return m_addr; }
    size_t size() const { return m_size; }

private:
    void * m_addr = nullptr;
    size_t m_size = 0;
};

// [TAG_WEIGHT_ARENA_READ] the file-scope request flag that llama_mmap::impl consults when it
// makes a host range. Off by default (a plain file mapping, as always); the C API
// llama_set_weights_arena_read turns it on around a load so the loader's mmap object reads the
// tensor bytes into a single private anonymous arena instead of mapping the file. Not sticky: it
// only affects mappings created while it is set. llama.cpp's llama_set/get_weights_arena_read
// forward to these.
void llama_mmap_set_weights_arena_read(bool value);
bool llama_mmap_get_weights_arena_read(void);

using llama_memory_ranges = std::vector<llama_memory_range>;

// Prefetch the host pages covering these memory ranges.
void llama_prefetch(llama_memory_ranges mr);

size_t llama_path_max();
