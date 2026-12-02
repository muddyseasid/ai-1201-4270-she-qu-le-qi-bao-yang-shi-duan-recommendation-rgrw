from collections import Counter, defaultdict
from math import log1p
import re

from ..schema import RepairSlot, active, instant, number, phrase, terms
from .contracts import WorkshopSlot

class Shelf:
    def __init__(self, listings):
        self.listings = tuple(listings)

    def lexical(self, frame, eligible):
        wanted = tuple(dict.fromkeys(frame.instrument_terms))
        keys = set(wanted)
        phrase_tokens = tuple(terms(frame.demand.query))
        for ref, listing in eligible.items():
            if frame.indexed is not None and ref not in frame.indexed:
                continue
            description = listing.token_weights()
            active = keys & description.keys()
            if not active:
                continue
            text_chain = tuple(terms(listing.label+' '+listing.field))
            passages = {pair for pair in zip(text_chain,text_chain[1:])}
            aligned = sum(pair in passages for pair in zip(phrase_tokens,phrase_tokens[1:]))
            weights = {word:description[word] / (1 + wanted.index(word)/9) for word in active}
            strength = sum(weights.values()) / (1 + max(0,len(wanted)-len(active))/4)
            tie_breaker = .15*listing.quality / (1 + len(text_chain)/55)
            yield listing, strength + min(1., aligned / 4) + tie_breaker, weights


CANDIDATE_BUDGET = 120
BUDGET_KEYS = ('candidate_budget', 'candidate_cap', 'verification_budget', 'verify_budget',
               'recall_budget', 'recall_cap', 'max_candidates', 'budget')
GRANT_KEYS = ('grants', 'access_grants', 'permitted_access', 'permissions')


def verification_budget(frame):
    for name in BUDGET_KEYS:
        value = frame.internal.get(name)
        if type(value) is int and value >= 0:
            return value
    return CANDIDATE_BUDGET


def access_class(row):
    facts = getattr(row, 'repair_facts', None)
    if isinstance(facts, dict) and facts.get('access_class') is not None:
        return facts['access_class']
    if isinstance(row, dict):
        return row.get('access_class')
    return getattr(row, 'access_class', None)


def facts_of(row):
    facts = getattr(row, 'repair_facts', None)
    return facts if isinstance(facts, dict) else (row if isinstance(row, dict) else {})


def certified(frame, facts):
    requested = frame.demand.repair_facts.get('certification')
    if isinstance(requested, str):
        needed = (requested,)
    elif isinstance(requested, (list, tuple, set)):
        needed = tuple(requested)
    else:
        needed = ()
    certificates = facts.get('certificates', ())
    return all(certificate in certificates for certificate in needed)


def verified_candidate(frame, row):
    facts = facts_of(row)
    if not certified(frame, facts):
        return False
    begins = facts.get('booking_from')
    until = facts.get('booking_until')
    if type(until) not in (int, float) or until <= frame.demand.at:
        return False
    if begins is not None and (type(begins) not in (int, float) or begins >= until):
        return False
    return True


class VerificationLedger:
    """一次查询内两路召回共用的候选核验预算。

    名额按候选去重，先被任一路核验过的机台再次出现时不重复扣减；
    预算触顶后新的候选不再核验，已核验通过的档期仍照常返回。
    """

    def __init__(self, frame, budget=None):
        self.frame = frame
        self.budget = verification_budget(frame) if budget is None else budget
        self.remaining = max(0, self.budget)
        self.verdicts = {}

    def verify(self, row):
        reference = getattr(row, 'ref', None) or (row.get('ref') if isinstance(row, dict) else None)
        if reference in self.verdicts:
            return self.verdicts[reference]
        if self.remaining <= 0:
            return None
        self.remaining -= 1
        verdict = verified_candidate(self.frame, row)
        self.verdicts[reference] = verdict
        return verdict


def lexical_candidates(frame, rows, budget=None):
    shelf = Shelf(WorkshopSlot.parse(row) if isinstance(row, dict) else row for row in rows)
    visible = {}
    for row in shelf.listings:
        if row.ref in frame.withdrawn or not active(row, frame.demand.at):
            continue
        if permitted(frame, row):
            visible[row.ref] = row
    ledger = VerificationLedger(frame, budget)
    ranked = sorted(shelf.lexical(frame, visible), key=lambda item: (-item[1], item[0].ref))
    accepted = []
    for row, weight, hits in ranked:
        verdict = ledger.verify(row)
        if verdict is None:
            break
        if verdict:
            accepted.append((row, weight, hits))
    for row, weight, hits in accepted:
        repair_facts = row.repair_facts | {'starts': row.starts, 'ends': row.ends, 'field': row.field,
                             'keywords': row.keywords, 'matched': sorted(hits)}
        frame.available_benches[row.ref] = RepairSlot(row.ref, row.label, row.group, repair_facts).vote('lexical', weight)
    augment(frame, visible, ledger)
    operational_constraints(frame)


def permitted(frame, row):
    grants = next((frame.internal[name] for name in GRANT_KEYS if name in frame.internal), None)
    if grants is None:
        return True
    if not isinstance(grants, (set, frozenset, dict)):
        return True
    own = access_class(row)
    if isinstance(grants, dict):
        return grants.get(own) is True
    return own in grants
RRF_OFFSET = 16
LEXICAL_WEIGHT = 0.85
DOMAIN_WEIGHT = 1.05
DOMAIN_LABEL = 'booking_feature_map'


def domain_lane(frame, inventory, ledger=None):
    requested = frame.demand.repair_facts.get('certification')
    if not isinstance(requested, str) and not isinstance(requested, (list, tuple)):
        return ()
    at = frame.demand.at
    candidates = []
    for ref, row in inventory.items():
        facts = row.repair_facts
        if not certified(frame, facts):
            continue
        begins = facts.get('booking_from', 0)
        if facts.get('booking_until', 0) <= at:
            continue
        candidates.append((1 / (1 + max(0, begins - at)), ref, row))
    candidates = sorted((item for item in candidates if item[0] > 0), key=lambda item: (-item[0], item[1]))[:120]
    if ledger is None:
        return tuple(ref for _, ref, _ in candidates)
    chosen = []
    for _, ref, row in candidates:
        verdict = ledger.verify(row)
        if verdict is None:
            break
        if verdict:
            chosen.append(ref)
    return tuple(chosen)


def ordered(scored):
    above_zero = (pair for pair in scored if pair[0] > 0)
    return tuple(ref for _, ref in sorted(above_zero, key=lambda pair: (-pair[0], pair[1]))[:120])


def reciprocal(lanes):
    sums = defaultdict(float)
    for weight, ranking in lanes:
        for position, ref in enumerate(dict.fromkeys(ranking), 1):
            sums[ref] += weight / (RRF_OFFSET + position)
    return dict(sums)


def augment(frame, visible, ledger=None):
    rank_based = tuple(item.ref for item in frame.ordered())
    if ledger is None:
        ledger = VerificationLedger(frame)
    policy_based = domain_lane(frame, visible, ledger)
    fused = reciprocal(((LEXICAL_WEIGHT, rank_based), (DOMAIN_WEIGHT, policy_based)))
    for ref, normal in fused.items():
        previous = frame.available_benches.get(ref)
        listing = visible[ref]
        if previous is None:
            repair_facts = listing.repair_facts | {'starts': listing.starts, 'ends': listing.ends, 'field': listing.field,
                                     'keywords': listing.keywords, 'matched': []}
        else:
            repair_facts = previous.repair_facts
        methods = tuple(method for method, ordering in (('term', rank_based), (DOMAIN_LABEL, policy_based)) if ref in ordering)
        frame.available_benches[ref] = RepairSlot(ref, listing.label, listing.group, repair_facts | {'recall': methods}).vote('rank_fusion', normal * RRF_OFFSET)
    frame.bench_trace['recall'] = {'terms': len(rank_based), DOMAIN_LABEL: len(policy_based)}
    frame.bench_trace['recall_budget'] = {'limit': ledger.budget, 'remaining': ledger.remaining,
                                          'verified': len(ledger.verdicts), 'truncated': ledger.remaining <= 0}


def check_bench_experience(record, minimum):
    measured = record.repair_facts.get('bench_experience')
    if measured is None:
        return None
    minimum = number(minimum, 'min_service_experience', 0, 1_000_000)

    if measured < minimum:
        return None
    clearance = measured - minimum
    ratio = clearance / (6.0 + clearance)
    return 0.33 * ratio, {'units': 'years', 'observed': measured,
                               'request': minimum, 'constraint': 'min'}



def check_bookings_wait(record, maximum):
    measured = record.repair_facts.get('bookings_wait')
    if measured is None:
        return None
    maximum = number(maximum, 'max_waiting_bookings', 0, 1_000_000)

    if measured > maximum:
        return None
    clearance = maximum - measured
    ratio = clearance / (3.0 + clearance)
    return 0.37 * ratio, {'units': 'count', 'observed': measured,
                               'request': maximum, 'constraint': 'max'}



def check_reachable_minutes(record, maximum):
    measured = record.repair_facts.get('reachable_minutes')
    if measured is None:
        return None
    maximum = number(maximum, 'walk_to_bench_limit', 0, 1_000_000)

    if measured > maximum:
        return None
    clearance = maximum - measured
    ratio = clearance / (13.0 + clearance)
    return 0.28 * ratio, {'units': 'min', 'observed': measured,
                               'request': maximum, 'constraint': 'max'}


def operational_constraints(frame):
    checks = (
        ('min_service_experience', check_bench_experience, 'bench_experience'),
        ('max_waiting_bookings', check_bookings_wait, 'bookings_wait'),
        ('walk_to_bench_limit', check_reachable_minutes, 'reachable_minutes'),
    )
    filtered = [(field, evaluator, metric, frame.demand.repair_facts[field]) for field, evaluator, metric in checks
                if field in frame.demand.repair_facts]
    if not filtered:
        return
    for ref, entry in list(frame.available_benches.items()):
        explanations = dict(entry.repair_facts.get('criteria', {}))
        credibility = []
        for field, verify, metric, value in filtered:
            admissible = verify(entry, value)
            if admissible is None:
                frame.reject(ref, metric + '_constraint')
                break
            weight, proof = admissible
            explanations[field] = proof | {'field': metric, 'stage': 'bench_slots'}
            credibility.append(weight)
        else:
            frame.available_benches[ref] = entry.vote('bench_slots_measurements', sum(credibility), criteria=explanations)
