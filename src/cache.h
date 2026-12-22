#pragma once
#include "raw_engine.h"

class ImageCache {
public:
    void SetLimit(size_t bytes) { limit_ = std::max<size_t>(128u << 20, bytes); Evict(); }
    size_t Limit() const { return limit_; }
    size_t Bytes() const { return bytes_; }
    int Count() const { return (int)map_.size(); }
    void Pin(const std::wstring &key) { pinned_ = key; }

    std::shared_ptr<ImageData> Get(const std::wstring &key) {
        auto it = map_.find(key);
        if (it == map_.end()) return nullptr;
        Touch(key);
        return it->second;
    }

    bool Contains(const std::wstring &key) const { return map_.find(key) != map_.end(); }

    void Put(const std::wstring &key, const std::shared_ptr<ImageData> &img) {
        if (!img) return;
        auto it = map_.find(key);
        if (it != map_.end()) {
            bytes_ -= it->second->Bytes();
            it->second = img;
            bytes_ += img->Bytes();
            Touch(key);
        } else {
            map_[key] = img;
            lru_.push_front(key);
            iter_[key] = lru_.begin();
            bytes_ += img->Bytes();
        }
        // Release the oldest texture outside the largest possible prefetch
        // window (current + six ahead + three behind). Host frames must also
        // retire stale textures after the decoder hits its residency budget.
        if(map_.size()>10){
            size_t rank=0;
            std::wstring retire;
            for(const auto &k:lru_){
                if(++rank>10 && k!=pinned_ && map_.at(k)->texture)retire=k;
            }
            if(!retire.empty())Erase(retire);
        }
        Evict();
    }

    void Erase(const std::wstring &key) {
        auto it = map_.find(key);
        if (it == map_.end()) return;
        bytes_ -= it->second->Bytes();
        map_.erase(it);
        auto li = iter_.find(key);
        if (li != iter_.end()) {
            lru_.erase(li->second);
            iter_.erase(li);
        }
    }

    // Keep the current frame and the complete active prefetch window.
    // Outside it, retire cold GPU frames before the next upload exhausts
    // the shared texture budget. Host-only cache entries are unaffected.
    void ReserveShared(size_t capacity, size_t frame, const std::vector<std::wstring>& keep) {
        if(!frame||capacity<frame)return;
        size_t used=0;
        for(const auto &kv:map_)if(kv.second->texture)
            used+=size_t(kv.second->w)*kv.second->h*4;
        const size_t target=capacity-std::min(capacity,frame*2);
        if(used<=target)return;
        std::vector<std::wstring> discard;
        for(auto it=lru_.rbegin();it!=lru_.rend()&&used>target;++it){
            const auto &im=map_.at(*it);
            if(!im->texture||*it==pinned_||std::find(keep.begin(),keep.end(),*it)!=keep.end())continue;
            used-=size_t(im->w)*im->h*4;
            discard.push_back(*it);
        }
        for(const auto &k:discard)Erase(k);
    }

    void Clear() {
        map_.clear();
        lru_.clear();
        iter_.clear();
        bytes_ = 0;
        pinned_.clear();
    }

private:
    void Touch(const std::wstring &key) {
        auto li = iter_.find(key);
        if (li == iter_.end()) {
            lru_.push_front(key);
            iter_[key] = lru_.begin();
            return;
        }
        lru_.splice(lru_.begin(), lru_, li->second);
    }

    void Evict() {
        while (bytes_ > limit_ && map_.size() > 1 && !lru_.empty()) {
            std::wstring victim;
            bool found = false;
            for (auto rit = lru_.rbegin(); rit != lru_.rend(); ++rit) {
                if (*rit != pinned_) {
                    victim = *rit;
                    found = true;
                    break;
                }
            }
            if (!found) break;
            Erase(victim);
        }
    }

    std::unordered_map<std::wstring, std::shared_ptr<ImageData>> map_;
    std::list<std::wstring> lru_;
    std::unordered_map<std::wstring, std::list<std::wstring>::iterator> iter_;
    std::wstring pinned_;
    size_t bytes_ = 0;
    size_t limit_ = (size_t)1536 << 20;
};
