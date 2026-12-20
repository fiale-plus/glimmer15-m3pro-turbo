#include <metal_stdlib>
using namespace metal;

constant uint DF_TOP=16, DF_RANK=256, DF_LOGIT_GROUPS=(VOCAB+1023)/1024;
struct MergeArgs { uint input_groups; };
inline bool df_better(LogitWinner a, LogitWinner b) {
    return a.value > b.value || (a.value == b.value && a.id < b.id);
}
inline LogitWinner df_invalid() { return {-INFINITY,0xffffffffu}; }

// One SIMD group per 128 logits. Merge the eight local sorted lists in shared memory.
inline void df_merge8(threadgroup LogitWinner* lists, device LogitWinner* out, uint group, uint tid) {
    for (uint stride=1; stride<=4; stride*=2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint list=tid/DF_TOP, i=tid%DF_TOP;
        auto a=lists[tid];
        auto other=lists+(list^stride)*DF_TOP;
        uint lo=0, hi=DF_TOP;
        while (lo<hi) {
            uint mid=(lo+hi)/2;
            if ((list&stride) ? !df_better(a,other[mid]) : df_better(other[mid],a)) lo=mid+1;
            else hi=mid;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (i+lo<DF_TOP) lists[(list&~stride)*DF_TOP+i+lo]=a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid<DF_TOP) out[group*DF_TOP+tid]=lists[tid];
}

kernel void df_top16(device const float* logits, device LogitWinner* out,
                     uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint row=group/DF_LOGIT_GROUPS+1, tile=(group%DF_LOGIT_GROUPS)*1024;
    threadgroup LogitWinner lists[8*DF_TOP];
    // 128 threads are four SIMD groups, not eight. Each SIMD group must
    // cover two 128-logit shards and initialize both lists before merging.
    for (uint shard=sg; shard<8; shard+=4) {
        uint base=tile+shard*128+lane;
        float4 v;
        for (uint i=0; i<4; ++i) v[i]=base+32*i<VOCAB ? logits[row*VOCAB+base+32*i] : -INFINITY;
        for (uint j=0; j<DF_TOP; ++j) {
            float m=max(max(v.x,v.y),max(v.z,v.w));
            uint i=m==v.x ? 0 : m==v.y ? 1 : m==v.z ? 2 : 3;
            auto winner=reduce_winner(m,m==-INFINITY ? 0xffffffffu : base+32*i);
            if (!lane) lists[shard*DF_TOP+j]=winner;
            if (winner.id==base+32*i) v[i]=-INFINITY;
        }
    }
    // All 128 lanes have one element for the merge tree.
    df_merge8(lists,out,group,tid);
}

kernel void df_merge_top16(device const LogitWinner* in, device LogitWinner* out, constant MergeArgs& p,
                           uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint groups=(p.input_groups+7)/8, row=group/groups, i=(group%groups)*8+tid/DF_TOP;
    threadgroup LogitWinner lists[8*DF_TOP];
    lists[tid]=i<p.input_groups ? in[(row*p.input_groups+i)*DF_TOP+tid%DF_TOP] : df_invalid();
    df_merge8(lists,out,group,tid);
}

// Materialize just the sparse lattice: one 256-element dot per edge.
kernel void df_lattice(device const LogitWinner* candidates, device const float4* gate,
                       device const ushort4* predecessor, device const ushort4* successor,
                       device float* scores, device const uint* anchor,
                       uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint row=group/(DF_TOP*DF_TOP), edge=group%(DF_TOP*DF_TOP), from=edge/DF_TOP, to=edge%DF_TOP;
    if (!row && from) return;
    uint prev=row ? candidates[(row-1)*DF_TOP+from].id : *anchor;
    auto cand=candidates[row*DF_TOP+to];
    float total=0;
    for (uint i=lane; i<DF_RANK/4; i+=32) {
        auto a=bf16_weight(predecessor,prev*(DF_RANK/4)+i);
        auto b=bf16_weight(successor,cand.id*(DF_RANK/4)+i);
        total+=dot(a*gate[(row+1)*(DF_RANK/4)+i],b);
    }
    total=simd_sum(total);
    if (!lane) scores[group]=cand.value+total;
}

kernel void df_walk(device const LogitWinner* candidates, device const float* scores, device uint* tokens,
                    constant DraftArgs& p, uint lane [[thread_index_in_simdgroup]]) {
    uint pred=0;
    for (uint row=0; row+1<p.count; ++row) {
        float value=lane<DF_TOP ? scores[(row*DF_TOP+pred)*DF_TOP+lane] : -INFINITY;
        auto next=reduce_winner(value,lane);
        pred=next.id;
        if (!lane) tokens[row]=candidates[row*DF_TOP+pred].id;
    }
}
