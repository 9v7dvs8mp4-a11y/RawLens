/* -*- C++ -*-
 * File: nikon_he_decode.cpp
 * Copyright (C) 2026 Dmitri Sotnikov
 * Copyright (C) 2026 Yurun Zi (code generated
 *   with assistance from GLM 5.2 and GPT 5.5)
 *
   Nikon HE image-level decoder implementation

LibRaw is free software; you can redistribute it and/or modify
it under the terms of the one of two licenses as you choose:

1. GNU LESSER GENERAL PUBLIC LICENSE version 2.1
   (See file LICENSE.LGPL provided in LibRaw distribution archive for details).

2. COMMON DEVELOPMENT AND DISTRIBUTION LICENSE (CDDL) Version 1.0
   (See file LICENSE.CDDL provided in LibRaw distribution archive for details).

 */

// Nikon HE image-level decoder — implementation.
//
// See nikon_he_decode.h for the public API.

#include "../../../internal/rawlens_job.h"
#include "nikon_he_decode.h"
#include "nikon_he_predecessor.h"
#include "nikon_he_precinct_decode.h"
#include "nikon_he_predict_lut.h"
#include "nikon_he_simd.h"

#include <atomic>
#include <memory>
#include <algorithm>
#include <vector>

namespace nikon_he {

static uint32_t read_be24(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 16)
         | (static_cast<uint32_t>(p[1]) << 8)
         | static_cast<uint32_t>(p[2]);
}

static int tile_working_rows(int image_height, int tile, int n_tiles) {
    const bool is_last = (tile == n_tiles - 1);
    if (is_last && (image_height % 64) != 0) {
        return (image_height % 64) / 2;
    }
    return kStripesPerTile;
}

HeDecodeResult decode_nikon_he_image(
    const uint8_t* precinct_data,
    size_t precinct_stream_size,
    int image_width,
    int image_height,
    const int32_t* lut,
    uint16_t* out_bayer) {

    HeDecodeResult result = {false, 0, 0};

    if (!precinct_data || precinct_stream_size < 68 || image_width <= 0 || image_height <= 0) {
        return result;
    }

    const int half_pass_W = image_width / 2;
    LayoutInfo layout_info;
    SubbandConfig config[26];
    compute_subband_layout(half_pass_W, config, layout_info);
    const LayoutInfo* li = config[0].layout_info;

    const uint8_t* predict_lut = build_prediction_lookup_table();

    const int n_tiles = (image_height + 63) / 64;
    const int n_file_precincts = n_tiles * 16 + 2;
    const int stripe_ints = compute_buf_stripe_ints(li);
    const int kband = compute_kband(li);

    std::vector<const uint8_t*> prec_ptrs(static_cast<size_t>(n_file_precincts), nullptr);
    std::vector<size_t> prec_sizes(static_cast<size_t>(n_file_precincts), 0);

    const uint8_t* cursor = precinct_data;
    size_t remaining = precinct_stream_size;
    int n_walked = 0;

    for (int p = 0; p < n_file_precincts; p++) {
        if (remaining < 3) break;
        const uint32_t sz = read_be24(cursor);
        if (sz == 0) break;
        const size_t full_size = static_cast<size_t>(sz) + 12;
        if (full_size > remaining) break;
        prec_ptrs[static_cast<size_t>(p)] = cursor;
        prec_sizes[static_cast<size_t>(p)] = full_size;
        cursor += full_size;
        remaining -= full_size;
        n_walked++;

        if ((p & 0xF) == 15 && remaining >= 6) {
            cursor += 6;
            remaining -= 6;
        }
    }
    // RawLens: each precinct covers four Bayer rows. Never enqueue an
    // incomplete tile: later tile readers require valid precinct pointers.
    // The final 64-row tile can be partial (Z8 FX has 1380 precincts).
    if (n_walked < (image_height + 3) / 4) return result;

    const size_t coeff_count =
        static_cast<size_t>(n_tiles) * kStripesPerTile * stripe_ints;
    std::unique_ptr<int32_t[]> tile_coeff_buf(new int32_t[coeff_count]);
    // Step 2 needs the preceding H and following L row. Recompute those
    // halos from immutable coefficients instead of storing a frame of L/H.
    const int merged_stride = 2 * kband;
    if (kband < image_width / 2) return result;
    const int workers = std::min(n_tiles,openmp_max_threads());
    const size_t worker_stride = size_t(kStripesPerTile+2)*merged_stride;
    std::unique_ptr<int32_t[]> merged(new int32_t[workers*worker_stride]);
    const int loop_n_tiles = n_tiles;
    const auto ticket = rawlens_job::current();
    std::atomic<bool> ok{true};

#if defined(_OPENMP)
#pragma omp parallel
#endif
    {
        TileWorkScratch scratch;
        TileHorizStore store;
        PrecinctPredecessorState pred_state;
        pred_state.init(config);

        // Separate stripe ownership eliminates the ordered hand-off.
        // The OpenMP barrier publishes the completed stripes to step 1.
#if defined(_OPENMP)
#pragma omp for schedule(dynamic, 1)
#endif
        for (int t = 0; t < loop_n_tiles; ++t) {
            if (ticket.stale()) ok.store(false, std::memory_order_relaxed);
            if (!ok.load(std::memory_order_relaxed)) continue;
            pred_state.reset_for_new_tile();
            const int base=t*16;
            const int count=std::min(kPrecinctsPerTile,n_walked-base);
            if (!decode_tile_entropy_horizontal(
                prec_ptrs.data()+base,prec_sizes.data()+base,
                image_width,config,pred_state,predict_lut,scratch,store,count)) {
                ok.store(false,std::memory_order_relaxed);
                continue;
            }
            apply_tile_vertical_idwt(config,store,tile_coeff_buf.get(),t,
                                     nullptr,t==0,t==n_tiles-1,scratch);
        }
    }

    if (!ok.load(std::memory_order_relaxed)) return result;

#if defined(_OPENMP)
#pragma omp parallel for num_threads(workers) schedule(dynamic, 1)
#endif
    for(int t=0;t<n_tiles;++t){
        if(ticket.stale()){ok.store(false,std::memory_order_relaxed);continue;}
        int worker=0;
#if defined(_OPENMP)
        worker=omp_get_thread_num();
#endif
        const int rows=tile_working_rows(image_height,t,n_tiles);
        if(!rows)continue;
        const int first=t*kStripesPerTile;
        const int above=t!=0;
        const int below=first+rows<image_height/2;
        const int start=first-above;
        const int end=first+rows+below;
        const int32_t* src=tile_coeff_buf.get()+size_t(start)*stripe_ints;
        int32_t* tmp=merged.get()+worker*worker_stride;
        // For a single unpaired final row keep the original zero neighbour.
        if(!below && t+1<n_tiles)
            std::fill_n(tmp+(end-start)*merged_stride,merged_stride,0);
        step1_merge_4_to_2(src+kband,src,src+3*kband,src+2*kband,
            end-start,image_width/2,stripe_ints,stripe_ints,tmp,tmp+kband,
            merged_stride,start==0,end==image_height/2 && image_height%64!=1);
        src+=above*stripe_ints;
        tmp+=above*merged_stride;
        step2_bayer_rows(src+kband,tmp,tmp+kband,src+2*kband,
            rows,image_width/2,stripe_ints,merged_stride,lut,out_bayer,
            image_width,t*64,t==0,t+1==n_tiles);
    }
    if(!ok.load(std::memory_order_relaxed))return result;

    result.success = true;
    result.tiles_decoded = n_tiles;
    for(int t=0;t<n_tiles;++t)
        result.total_precincts += std::min(kPrecinctsPerTile,n_walked-t*16);
    return result;
}

}  // namespace nikon_he
