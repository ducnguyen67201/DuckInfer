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

struct KVBlockHandle {
    std::size_t   id;
    std::uint64_t generation;
    std::uint64_t epoch;

    friend bool operator==(const KVBlockHandle &, const KVBlockHandle &) = default;
};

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

// Device addresses stay in the backend. The manager serializes binding, release and accounting.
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

class KVCapacityBusy : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};

struct KVBlockState;
struct KVBlockTable;

// A lease keeps one manager-owned table alive. Only one worker may grow or truncate it at a time.
class KVBlockLease {
  public:
    ~KVBlockLease();
    KVBlockLease(const KVBlockLease &)             = delete;
    KVBlockLease & operator=(const KVBlockLease &) = delete;

    KVPageStore &                  store() const noexcept;
    // Reacquire the view after reserve or truncate.
    std::span<const KVBlockHandle> block_table() const noexcept;
    // Before binding a decoder, attach full matches and leave one token for logits.
    std::size_t                    attach_prefix(std::span<const std::uint32_t> prompt);
    // Publish only after all layers have completed the prompt, including any GPU work.
    void                           publish_prefix(std::span<const std::uint32_t> prompt);
    std::size_t                    shared_tokens() const noexcept;
    bool                           prefix_enabled() const noexcept;
    void                           reserve(std::size_t total_tokens);
    void                           truncate(std::size_t committed_tokens) noexcept;
    // A failed device drain makes reuse unsafe for the rest of this manager's lifetime.
    void                           poison() noexcept;

  private:
    friend class KVBlockManager;
    KVBlockLease(std::shared_ptr<KVBlockState> state, std::size_t credits);

    std::shared_ptr<KVBlockState> state_;
    KVBlockTable &                table_;
};

class KVBlockManager {
  public:
    struct Ready {
        std::unique_ptr<KVBlockLease> lease;
    };

    struct Wait {};

    struct Reject {
        std::string reason;
    };

    using Admission = std::variant<Ready, Wait, Reject>;

    explicit KVBlockManager(std::unique_ptr<KVPageStore> store, std::size_t prefix_bytes = 0);

    // Ready holds the entire prompt and output budget. Wait and Reject consume no credits.
    [[nodiscard]] Admission       reserve(std::size_t token_capacity) const;
    // Standalone callers either require immediate admission or pay for pages as they grow.
    std::unique_ptr<KVBlockLease> require(std::size_t token_capacity) const;
    std::unique_ptr<KVBlockLease> direct() const;
    KVBlockUsage                  usage() const;

  private:
    std::shared_ptr<KVBlockState> state_;
};

}  // namespace duckinfer

#endif  // DUCKINFER_ENGINE_KV_CACHE_KV_BLOCK_MANAGER_HPP
