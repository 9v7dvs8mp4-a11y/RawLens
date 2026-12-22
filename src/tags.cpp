#include "tags.h"
#include <filesystem>
#include <fstream>
#include <sstream>
#include <cwctype>

std::wstring TagStore::keyOf(const std::wstring &p) const {
    std::wstring k = p;
    for (auto &c : k) c = (wchar_t)towlower(c);
    return k;
}

void TagStore::Load(const std::wstring &path) {
    path_ = path;
    entries_.clear();
    dirty_ = false;
    std::ifstream f(std::filesystem::path(path), std::ios::binary);
    if (!f) return;
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        size_t t1 = line.find('\t');
        if (t1 == std::string::npos) continue;
        size_t t2 = line.find('\t', t1 + 1);
        if (t2 == std::string::npos) continue;
        int rating = atoi(line.substr(0, t1).c_str());
        bool keep = atoi(line.substr(t1 + 1, t2 - t1 - 1).c_str()) != 0;
        std::string pathUtf8 = line.substr(t2 + 1);
        std::wstring wpath = WidenUtf8(pathUtf8);
        if (wpath.empty()) continue;
        Entry e;
        e.tag.rating = rating < 0 ? 0 : (rating > 5 ? 5 : rating);
        e.tag.keep = keep;
        e.original = wpath;
        entries_[keyOf(wpath)] = e;
    }
}

TagInfo TagStore::Get(const std::wstring &file) const {
    auto it = entries_.find(keyOf(file));
    return it == entries_.end() ? TagInfo{} : it->second.tag;
}

void TagStore::SetRating(const std::wstring &file, int rating) {
    rating = rating < 0 ? 0 : (rating > 5 ? 5 : rating);
    std::wstring key = keyOf(file);
    auto it = entries_.find(key);
    if (it == entries_.end()) {
        if (rating == 0) return;
        Entry e;
        e.original = file;
        e.tag.rating = rating;
        entries_[key] = e;
    } else {
        it->second.tag.rating = rating;
        it->second.original = file;
    }
    dirty_ = true;
    Save();
}

void TagStore::SetKeep(const std::wstring &file, bool keep) {
    std::wstring key = keyOf(file);
    auto it = entries_.find(key);
    if (it == entries_.end()) {
        if (!keep) return;
        Entry e;
        e.original = file;
        e.tag.keep = true;
        entries_[key] = e;
    } else {
        it->second.tag.keep = keep;
        it->second.original = file;
    }
    dirty_ = true;
    Save();
}

bool TagStore::ToggleKeep(const std::wstring &file) {
    TagInfo t = Get(file);
    t.keep = !t.keep;
    SetKeep(file, t.keep);
    return t.keep;
}

void TagStore::Save() {
    if (!dirty_ || path_.empty()) return;
    std::string out;
    out.reserve(entries_.size() * 96);
    for (auto &kv : entries_) {
        const Entry &e = kv.second;
        out += std::to_string(e.tag.rating);
        out += '\t';
        out += e.tag.keep ? '1' : '0';
        out += '\t';
        out += NarrowUtf8(e.original);
        out += '\n';
    }
    std::wstring tmp = path_ + L".tmp";
    {
        std::ofstream f(std::filesystem::path(tmp), std::ios::binary | std::ios::trunc);
        if (!f) return;
        f.write(out.data(), (std::streamsize)out.size());
        if (!f.good()) return;
    }
    if (!MoveFileExW(tmp.c_str(), path_.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        DeleteFileW(tmp.c_str());
        return;
    }
    dirty_ = false;
}
