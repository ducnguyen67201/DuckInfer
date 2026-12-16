#ifndef DUCKINFER_ENGINE_KV_CACHE_KV_BLOCK_MANAGER_HPP
#define DUCKINFER_ENGINE_KV_CACHE_KV_BLOCK_MANAGER_HPP

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>

namespace duckinfer {

// A block table stores these handles. The epoch identifies the pool. The generation changes
// each time the pool reuses a page ID.
struct KVBlockHandle {
    std::size_t   id;
    std::uint64_t generation;
    std::uint64_t epoch;

    friend bool operator==(const KVBlockHandle &, const KVBlockHandle &) = default;
};

// Pool snapshot. Allocated pages have backing memory, leased pages have active readers or
// writers, and credits reserve room for requests to grow.
struct KVBlockUsage {
    std::size_t page_bytes;
    std::size_t max_pages;
    std::size_t allocated_pages;
    // A physical page can be active and indexed. Count it only once in the store.
    std::size_t leased_pages;
    std::size_t credited_pages;
    std::size_t prefix_pages;
    std::size_t cached_only_pages;
    std::size_t prefix_budget_bytes;
};

// A CPU or CUDA store binds logical handles to memory in RAM or VRAM.
// The manager serializes binding, release and accounting.
class KVPageStore {
  public:
    KVPageStore(
        std::size_t      page_tokens,
        std::size_t      max_pages,
        std::size_t      page_bytes,
        std::string_view device
    );
    virtual ~KVPageStore() = default;

    std::size_t page_tokens() const noexcept { return page_tokens_; }

    std::size_t max_pages() const noexcept { return max_pages_; }

    std::size_t page_bytes() const noexcept { return page_bytes_; }

    std::string_view device_name() const noexcept { return device_; }

    // Failed binds must leave the slot unbound. Unbind must never allocate.
    virtual void        bind(KVBlockHandle block)            = 0;
    virtual void        unbind(KVBlockHandle block) noexcept = 0;
    virtual std::size_t allocated_pages() const noexcept     = 0;

    virtual bool healthy() const noexcept { return true; }

  private:
    std::size_t page_tokens_;
    std::size_t max_pages_;
    std::size_t page_bytes_;
    std::string device_;
};

// An immediate reservation would fit after other requests return their credits.
class KVCapacityBusy : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};

struct KVBlockState;
struct KVBlockTable;
class KVBlockLease;

// One step borrows its request's lease. Roll back new bindings unless the worker commits.
class KVAppend {
  public:
    ~KVAppend();
    KVAppend(KVAppend && other) noexcept;
    KVAppend & operator=(KVAppend && other) noexcept;
    KVAppend(const KVAppend &)             = delete;
    KVAppend & operator=(const KVAppend &) = delete;

    // Borrows only the newly bound handles until commit or rollback.
    std::span<const KVBlockHandle> new_blocks() const noexcept;
    void                           commit() noexcept;

  private:
    friend class KVBlockLease;

    explicit KVAppend(KVBlockLease & lease) noexcept : lease_(&lease) {}

    void rollback() noexcept;

    KVBlockLease * lease_;
};

// One request holds this lease for the lifetime of its block table. Unless quarantined,
// destruction returns its credits and drops its page references. Only one worker may
// grow or truncate the table at a time.
class KVBlockLease {
  public:
    ~KVBlockLease();
    KVBlockLease(const KVBlockLease &)             = delete;
    KVBlockLease & operator=(const KVBlockLease &) = delete;

    KVPageStore & store() const noexcept;

    // Token p uses table[p / page_tokens] at slot p % page_tokens.
    // Reacquire the view after reserve or truncate.
    std::span<const KVBlockHandle> block_table() const noexcept;

    // Before binding a decoder, share matching full pages and leave at least one token for logits.
    std::size_t attach_prefix(std::span<const std::uint32_t> prompt);
    // Publish only after all layers have completed the prompt, including any GPU work.
    void        publish_prefix(std::span<const std::uint32_t> prompt);
    std::size_t shared_tokens() const noexcept;
    bool        prefix_enabled() const noexcept;

    // Limit writes to [position, position + count) and bind more pages only as needed.
    [[nodiscard]] KVAppend prepare_append(std::size_t position, std::size_t count);
    bool                   permits_append(std::size_t position, std::size_t count) const noexcept;
    void                   reserve(std::size_t total_tokens);
    // Return the retained token count. Rollback preserves earlier steps and shared pages.
    std::size_t            truncate(std::size_t committed_tokens) noexcept;
    // A failed device drain makes reuse unsafe for the rest of this manager's lifetime.
    void                   poison() noexcept;

  private:
    friend class KVBlockManager;
    friend class KVAppend;
    KVBlockLease(std::shared_ptr<KVBlockState> state, std::size_t credits);

    std::shared_ptr<KVBlockState> state_;
    KVBlockTable &                table_;
};

// Manages page credits, request block tables and reusable prefixes for one shared KV pool.
class KVBlockManager {
  public:
    // The caller takes ownership of a lease covering the full prompt and output budget.
    struct Ready {
        std::unique_ptr<KVBlockLease> lease;
    };

    // Retry after other requests release capacity.
    struct Wait {};

    // The requested capacity is invalid even if every page is free.
    struct Reject {
        std::string reason;
    };

    using Admission = std::variant<Ready, Wait, Reject>;

    explicit KVBlockManager(std::unique_ptr<KVPageStore> store, std::size_t prefix_bytes = 0);

    // Reserve credits up front. Only Ready consumes credits, and pages are bound on demand.
    [[nodiscard]] Admission reserve(std::size_t token_capacity) const;

    // require() throws on unsuccessful admission. direct() takes credits as the table grows.
    std::unique_ptr<KVBlockLease> require(std::size_t token_capacity) const;
    std::unique_ptr<KVBlockLease> direct() const;
    KVBlockUsage                  usage() const;

  private:
    std::shared_ptr<KVBlockState> state_;
};

}  // namespace duckinfer

#endif  // DUCKINFER_ENGINE_KV_CACHE_KV_BLOCK_MANAGER_HPP
