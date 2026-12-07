#pragma once

#include <Geode/Geode.hpp>
#include <vector>
#include "Protocol.hpp"

namespace gdzero {

// The level's collision-relevant objects, classified once per level so each step only
// has to look at positions.
class ObjectCache {
public:
    void ensureBuilt(GJBaseGameLayer* layer);
    void clear();

    struct Entry {
        GameObject* object;
        int category;  // proto::Category
        float param;   // category-specific scalar (speed portal multiplier / 4)
    };
    std::vector<Entry> const& entries() const { return m_entries; }

private:
    GJBaseGameLayer* m_layer = nullptr;
    unsigned int m_sourceCount = 0;
    std::vector<Entry> m_entries;
};

// True if either player's hitbox, grown by `margin` units, overlaps a hazard's hitbox.
// Used to keep practice checkpoints out of spikes.
bool playerTouchesHazard(GJBaseGameLayer* layer, ObjectCache& cache, float margin);

// Fills player[kPlayerFeatures] and objects[kMaxObjects * kObjFeatures] (zero-padded)
// and returns how many object rows are valid.
uint32_t buildObservation(GJBaseGameLayer* layer, ObjectCache& cache, bool holding,
                          float* player, float* objects);

} // namespace gdzero
