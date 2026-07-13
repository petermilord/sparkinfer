// CPU test for Scheduler::schedule() packing + forward-progress guarantee (no GPU needed).
// Regression cover for the starvation bug: schedule() must never return an empty batch
// while a runnable group exists, even when that group alone exceeds max_tokens_per_batch.

#include "sparkinfer/scheduler.h"
#include <cstdio>
#include <algorithm>

using namespace sparkinfer;
#define CHECK(x) do{ if(!(x)){ printf("FAIL: %s (line %d)\n", #x, __LINE__); return 1; } }while(0)

static int count_of(const ScheduleBatch& b, uint64_t id) {
    return (int)std::count(b.decode_seq_ids.begin(), b.decode_seq_ids.end(), id);
}

int main() {
    // 1. Oversized highest-priority group must still be admitted (the bug: it was starved).
    {
        Scheduler s(SchedulePolicy::CONTINUOUS_BATCHING, /*max_tokens_per_batch=*/4);
        s.add_sequence_group({/*group_id=*/1, /*num_seqs=*/10, /*max_new_tokens=*/16, /*priority=*/5});
        ScheduleBatch b = s.schedule();
        CHECK(!b.decode_seq_ids.empty());          // no starvation
        CHECK(b.total_tokens == 10);
        CHECK(count_of(b, 1) == 10);
    }

    // 2. Empty scheduler -> empty batch (no spurious work).
    {
        Scheduler s(SchedulePolicy::CONTINUOUS_BATCHING, 8);
        ScheduleBatch b = s.schedule();
        CHECK(b.decode_seq_ids.empty());
        CHECK(b.total_tokens == 0);
    }

    // 3. Priority ordering: the highest-priority group is admitted first; once the budget is
    //    consumed by it, a lower-priority group that would overflow is deferred.
    {
        Scheduler s(SchedulePolicy::CONTINUOUS_BATCHING, /*max=*/5);
        s.add_sequence_group({/*id=*/1, /*num_seqs=*/5, 16, /*priority=*/1});
        s.add_sequence_group({/*id=*/2, /*num_seqs=*/3, 16, /*priority=*/9});
        ScheduleBatch b = s.schedule();
        CHECK(count_of(b, 2) == 3);                // high priority admitted
        CHECK(count_of(b, 1) == 0);                // low priority overflows budget -> deferred
        CHECK(b.total_tokens == 3);
    }

    // 4. Packing multiple groups within budget.
    {
        Scheduler s(SchedulePolicy::CONTINUOUS_BATCHING, /*max=*/8);
        s.add_sequence_group({/*id=*/1, /*num_seqs=*/3, 16, /*priority=*/2});
        s.add_sequence_group({/*id=*/2, /*num_seqs=*/4, 16, /*priority=*/3});
        s.add_sequence_group({/*id=*/3, /*num_seqs=*/5, 16, /*priority=*/1});
        ScheduleBatch b = s.schedule();
        // priority order 2(4),1(3),3(5): 4+3=7 fit, +5 overflows 8 -> group 3 deferred.
        CHECK(count_of(b, 2) == 4);
        CHECK(count_of(b, 1) == 3);
        CHECK(count_of(b, 3) == 0);
        CHECK(b.total_tokens == 7);
    }

    // 5. Determinism: equal-priority groups pack in a stable (group_id) order regardless of
    //    insertion order, so a run is reproducible even though the backing map is unordered.
    {
        Scheduler s(SchedulePolicy::CONTINUOUS_BATCHING, /*max=*/2);
        s.add_sequence_group({/*id=*/7, /*num_seqs=*/2, 16, /*priority=*/1});
        s.add_sequence_group({/*id=*/3, /*num_seqs=*/2, 16, /*priority=*/1});
        ScheduleBatch b = s.schedule();
        CHECK(!b.decode_seq_ids.empty());
        CHECK(count_of(b, 3) == 2);                // lower group_id wins the tie
        CHECK(count_of(b, 7) == 0);
    }

    printf("scheduler_cpu_test: OK\n");
    return 0;
}
