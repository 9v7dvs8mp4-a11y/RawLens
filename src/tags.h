#pragma once
#include "common.h"

struct TagInfo {
    int rating = 0;
    bool keep = false;
};

class TagStore {
public:
    void Load(const std::wstring &path);
    TagInfo Get(const std::wstring &file) const;
    void SetRating(const std::wstring &file, int rating);
    void SetKeep(const std::wstring &file, bool keep);
    bool ToggleKeep(const std::wstring &file);
    void Save();
    size_t Count() const { return entries_.size(); }
    const std::wstring &Path() const { return path_; }

private:
    struct Entry {
        TagInfo tag;
        std::wstring original;
    };
    struct Less {
        bool operator()(const std::wstring &a, const std::wstring &b) const {
            return _wcsicmp(a.c_str(), b.c_str()) < 0;
        }
    };
    std::wstring keyOf(const std::wstring &p) const;
    std::map<std::wstring, Entry, Less> entries_;
    std::wstring path_;
    bool dirty_ = false;
};
