import json
from pathlib import Path
from unittest import TestCase

from reedservice.schema import BenchInquiry, RepairSlot, WorkshopReview
from reedservice.bench_slots import service
from reedservice.bench_slots import retrieval as engine
from reedservice.bench_slots.contracts import WorkshopSlot


DATA = json.loads((Path(__file__).resolve().parents[1] / 'sample_data' / 'reed_bench_availability.json').read_text(encoding='utf-8'))
ROWS = DATA['seed']['operations']['bench_slots']
DECODED = [WorkshopSlot.parse(row) for row in ROWS]
GRANTED = [WorkshopSlot.parse(dict(row, access_class='desk' if row['ref'] != 'replacement-c' else 'other')) for row in ROWS]
BASE_FACTS = ('report_at', 'certification', 'appointment_at', 'turnover_bias')
CLOCK = DATA['demand']['at']


def incoming(at=CLOCK, **repair_facts):
    request = DATA['demand'] | {'at': at, 'facts': {name: value for name, value in DATA['demand']['facts'].items()
                                                    if name in BASE_FACTS} | repair_facts}
    return WorkshopReview(BenchInquiry.parse(request))


class TestBusinessRules(TestCase):
    def test_reject_duplicate_references(self):
        # TRAP-14: same sheet has two competing updates for a single business key.
        updates = [ROWS[0], ROWS[0]]
        stored, denied = service.apply_patch([], updates, 1)
        self.assertEqual(stored, [])
        self.assertEqual([row['code'] for row in denied], ['duplicate_patch_key'] * 2)

    def test_all_supplied_rows_round_trip(self):
        stored, denied = service.apply_patch([], ROWS, 1)
        self.assertEqual(denied, [])
        self.assertEqual(len(stored), len(ROWS))
        actual = [type(row['ref']) for row in stored]
        self.assertEqual(actual, [str] * len(ROWS))

    def test_tombstone_writes_one_record(self):
        stored, _ = service.apply_patch([], ROWS, 1)
        after, denied = service.apply_patch(stored, [{'ref': ROWS[0]['ref'], 'delete': True}], 2)
        self.assertEqual(denied, [])
        self.assertEqual(len(after), len(stored) - 1)
        self.assertNotIn(ROWS[0]['ref'], {row['ref'] for row in after})


    def test_visibility_clock(self):
        # TRAP-42: a future record cannot influence the current decision.
        frame = incoming()
        frame.instrument_terms = tuple(ROWS[0]['keywords'])
        frame.internal['grants'] = {entry.get('access_class') for entry in ROWS}
        frame.bench_trace['rewritten'] = frame.demand.query
        service.evaluate(frame, ROWS)
        self.assertIn(ROWS[0]['ref'], frame.available_benches)
        self.assertNotIn(ROWS[-1]['ref'], frame.available_benches)
        frame.withdrawn.add(ROWS[0]['ref'])
        frame.available_benches.clear()
        service.evaluate(frame, ROWS)
        self.assertNotIn(ROWS[0]['ref'], frame.available_benches)

    def test_reciprocal_ranking(self):
        # TRAP-50: a higher raw-score scale does not alter rank fusion; ignore repeated keys.
        merged = engine.reciprocal(((2, ('b','a','a')), (1, ('a','b','c'))))
        bias = engine.RRF_OFFSET if hasattr(engine, 'RRF_OFFSET') else engine.rank_offset()
        self.assertAlmostEqual(merged['b'], 2 / (bias + 1) + 1 / (bias + 2))
        self.assertAlmostEqual(merged['a'], 2 / (bias + 2) + 1 / (bias + 1))
        self.assertLess(merged['c'], merged['a'])

    def test_index_emits_only_distinct_token_keys(self):
        pairs = list(service.index_rows(ROWS))
        self.assertEqual(len(set(pairs)), len(pairs))
        self.assertGreater(len(pairs), len(ROWS))

    def test_shared_verification_budget_truncates_recall(self):
        # Both recall lanes spend one shared per-request verification budget.
        frame = incoming()
        engine.lexical_candidates(frame, DECODED, budget=1)
        self.assertEqual(frame.bench_trace['recall']['terms'], 1)
        self.assertEqual(frame.bench_trace['recall']['booking_feature_map'], 1)
        self.assertEqual(frame.bench_trace['recall_budget']['verified'], 1)
        self.assertTrue(frame.bench_trace['recall_budget']['truncated'])

    def test_verified_candidates_survive_budget_truncation(self):
        # Once the shared budget is spent, already-verified candidates are still delivered.
        frame = incoming()
        engine.lexical_candidates(frame, DECODED, budget=1)
        self.assertIn(ROWS[0]['ref'], frame.available_benches)
        self.assertEqual(frame.bench_trace['recall_budget']['remaining'], 0)

    def test_permission_isolated_candidates_are_not_counted(self):
        # Unviewable benches do not spend budget nor change visible ordering or recall counts.
        frame = incoming()
        frame.instrument_terms = tuple(ROWS[0]['keywords'])
        frame.internal['grants'] = set()
        engine.lexical_candidates(frame, DECODED)
        self.assertEqual(frame.available_benches, {})
        self.assertEqual(frame.bench_trace['recall']['terms'], 0)
        self.assertEqual(frame.bench_trace['recall_budget']['verified'], 0)

    def test_permitted_candidates_follow_visible_order(self):
        # Only granted access classes are scored; hidden benches neither rank nor consume budget.
        frame = incoming()
        frame.instrument_terms = tuple(ROWS[0]['keywords'])
        frame.internal['grants'] = {'desk'}
        engine.lexical_candidates(frame, GRANTED, budget=10)
        self.assertIn(ROWS[0]['ref'], frame.available_benches)
        self.assertNotIn(ROWS[2]['ref'], frame.available_benches)
        self.assertEqual(frame.bench_trace['recall_budget']['verified'], 2)
        self.assertEqual(frame.bench_trace['recall_budget']['remaining'], 8)

    def test_shared_budget_is_configured_on_the_frame(self):
        frame = incoming()
        frame.internal['candidate_budget'] = 1
        engine.lexical_candidates(frame, DECODED)
        self.assertEqual(frame.bench_trace['recall_budget']['limit'], 1)
        self.assertTrue(frame.bench_trace['recall_budget']['truncated'])

    def test_missing_terms_are_supplemented_by_domain_recall(self):
        # Lexical lane finds nothing; certified benches with a live window still join the fused ranking.
        frame = incoming()
        frame.instrument_terms = ('unmatchedtoken',)
        engine.lexical_candidates(frame, DECODED)
        self.assertEqual(frame.bench_trace['recall']['terms'], 0)
        self.assertGreater(frame.bench_trace['recall']['booking_feature_map'], 0)
        recalled = {ref for ref, entry in frame.available_benches.items() if entry.repair_facts.get('recall')}
        self.assertTrue({ROWS[0]['ref'], ROWS[1]['ref']} <= recalled)
        self.assertNotIn(ROWS[2]['ref'], frame.available_benches)
