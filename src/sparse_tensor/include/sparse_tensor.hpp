#include <cstddef>
#include <utility>
#include <vector>
#include <ATen/ATen.h>

#include <iostream>
#include <unordered_map>
#include <shared_mutex>
#include <string>


class ConcurrentDictionary {
private:
    std::unordered_map<std::string, int> dict;
    mutable std::shared_mutex mutex; // mutable for use in const methods (read operations)

public:
    void addOrUpdate(const std::string& key, int value) {
        std::unique_lock<std::shared_mutex> lock(mutex); // Exclusive lock for writing
        dict[key] = value;
    }

    int get(const std::string& key) const {
        std::shared_lock<std::shared_mutex> lock(mutex); // Shared lock for reading
        auto it = dict.find(key);
        if (it != dict.end()) {
            return it->second;
        }
        return -1; // Or throw an exception
    }
};


class SparseTensor {
public:
  SparseTensor(at::Tensor indices, at::Tensor values, std::vector<long> size)
      : indices_(std::move(indices)), values_(std::move(values)), size_(std::move(size)) {}

    
private:
    at::Tensor indices_, values_;
    std::vector<long> size_;
};
