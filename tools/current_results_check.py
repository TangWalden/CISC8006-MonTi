"""Check current two-dataset saved summaries and tables; no ML or raw replay."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


ARMS = ('native', 'channel', 'random_channel', 'random_joint')
CONTROLS = ('native', 'random_channel', 'random_joint')
SEEDS = (0, 1, 2)
COHORTS = {'gossipcop': (909, 10515, 1221), 'yelpchi': (548, 2682, 2452)}
# The coefficient used by the frozen saved audit, not a new uncertainty model.
T95_DF2 = 4.302652729911275


def check(root):
    checks = 0
    hashes = {}

    def require(condition, message):
        nonlocal checks
        checks += 1
        if not condition:
            raise ValueError(message)

    def close(actual, expected, message):
        require(isinstance(actual, (int, float)) and not isinstance(actual, bool)
                and math.isfinite(actual)
                and math.isclose(actual, expected, rel_tol=1e-11, abs_tol=1e-9), message)

    def text(relative):
        content = (root / relative).read_bytes()
        hashes[relative] = hashlib.sha256(content).hexdigest()
        return content.decode('utf-8')

    def load(name):
        return json.loads(text('results/channel_full/' + name))

    def count(value):
        return isinstance(value, int) and not isinstance(value, bool) and value >= 0

    summary = load('summary.json')
    paired = load('paired_details.json')
    protocol = load('protocol_summary.json')
    execution = load('execution.json')
    require(summary['status'] == 'completed', 'The full comparison is not completed.')
    require(protocol['schema'] == 'channel_full_v1' and protocol['TEST_allowed'] is True,
            'Expected the frozen full two-channel comparison.')
    require(tuple(protocol['arms']) == ARMS, 'Unexpected comparison arms/order.')
    require(set(summary['datasets']) == set(protocol['datasets']) == set(COHORTS),
            'Both complete datasets must be retained.')
    require(summary['protocol_sha256'] == protocol['full_protocol_sha256']
            == execution['protocol_sha256'], 'Original protocol identities differ.')
    require(execution['source_commit'] == protocol['source_commit']
            and execution['method_source_commit'] == protocol['method_source_commit'],
            'Scientific source identities differ.')
    require(execution['guardian']['status'] == 'completed', 'Guardian is not completed.')
    require(hashes['results/channel_full/summary.json'] ==
            execution['collection_hashes']['summary.json']['sha256'],
            'Published summary bytes differ from the retained execution receipt.')
    require(paired['model_calls'] == paired['tensor_loads'] == 0,
            'Unexpected scope in the saved-only arithmetic receipt.')
    output = {}
    passed = []
    for dataset, (groups, occurrences, unique) in COHORTS.items():
        registered = protocol['datasets'][dataset]
        require(tuple(registered['seeds']) == SEEDS, dataset + ': wrong repetitions.')
        require(len(registered['test_groups']) == len(set(registered['test_groups'])) == groups,
                dataset + ': wrong complete group list.')
        require(registered['occurrences'] == occurrences and registered['unique_targets'] == unique,
                dataset + ': wrong registered denominator.')
        saved = summary['datasets'][dataset]
        metrics = saved['metrics']
        index = {(row['seed'], row['arm']): row for row in metrics}
        require(len(metrics) == len(index) == len(SEEDS) * len(ARMS)
                and set(index) == {(seed, arm) for seed in SEEDS for arm in ARMS},
                dataset + ': missing or duplicate seed/arm summary.')
        for (seed, arm), row in index.items():
            require(count(row['wrong']) and row['wrong'] <= occurrences
                    and row['occurrences'] == occurrences, dataset + ': invalid count/denominator.')
            close(row['MR'], 100 * row['wrong'] / occurrences, dataset + ': MR/count mismatch.')
            for field in ('actual_nodes', 'actual_edges', 'exchanged_edges'):
                require(count(row[field]), dataset + ': invalid physical cost count.')
            base = index[seed, 'native']
            require((row['actual_nodes'], row['actual_edges']) ==
                    (base['actual_nodes'], base['actual_edges']), dataset + ': graph budgets differ.')
            require(index[seed, 'native']['exchanged_edges'] == 0,
                    dataset + ': native arm has endpoint substitutions.')
            if arm != 'native':
                require(row['exchanged_edges'] == index[seed, 'channel']['exchanged_edges'],
                        dataset + ': random control edge dose differs.')
        means = {}
        for arm in ARMS:
            means[arm] = statistics.mean(index[seed, arm]['MR'] for seed in SEEDS)
            close(saved['means'][arm], means[arm], dataset + ': mean differs from seed summaries.')
        for control in CONTROLS:
            contrast = saved['contrasts'][control]
            other = paired['datasets'][dataset]['contrasts'][control]
            deltas = [100 * (index[seed, 'channel']['wrong'] - index[seed, control]['wrong'])
                      / occurrences for seed in SEEDS]
            require(len(contrast['deltas_pp']) == len(other['deltas_pp']) == len(SEEDS),
                    dataset + ': incomplete paired deltas.')
            for actual, second, wanted in zip(contrast['deltas_pp'], other['deltas_pp'], deltas):
                close(actual, wanted, dataset + ': paired delta differs from counts.')
                close(second, wanted, dataset + ': separate saved recount differs.')
            mean = statistics.mean(deltas)
            half = T95_DF2 * statistics.stdev(deltas) / math.sqrt(len(SEEDS))
            close(contrast['mean_pp'], mean, dataset + ': paired mean mismatch.')
            close(other['mean_pp'], mean, dataset + ': separate paired mean mismatch.')
            require(len(contrast['nominal_t95_conditional']) == 2,
                    dataset + ': incomplete conditional interval.')
            for actual, wanted in zip(contrast['nominal_t95_conditional'], (mean - half, mean + half)):
                close(actual, wanted, dataset + ': conditional interval mismatch.')
            require(contrast['all_repeats_positive'] == all(delta > 0 for delta in deltas),
                    dataset + ': repetition-direction flag mismatch.')
            gained, lost = contrast['gained_occurrences'], contrast['lost_occurrences']
            require(count(gained) and count(lost) and gained <= 3 * occurrences
                    and lost <= 3 * occurrences, dataset + ': invalid paired change counts.')
            require(gained - lost == sum(index[s, 'channel']['wrong'] - index[s, control]['wrong']
                                         for s in SEEDS), dataset + ': paired net-count mismatch.')
            require((gained, lost) == (other['gained_occurrences'], other['lost_occurrences']),
                    dataset + ': separate paired counts mismatch.')
            cases = contrast['group_seed_cases']
            require(set(cases) <= {'win', 'tie', 'loss'} and all(count(x) for x in cases.values())
                    and sum(cases.values()) == len(SEEDS) * groups,
                    dataset + ': incomplete group-case contrasts.')
        require(saved['selected_class_counts']['channel'] ==
                saved['selected_class_counts']['random_channel'],
                dataset + ': same-class control frequencies differ.')
        evaluation = saved['evaluation']
        require(evaluation['status'] == 'completed' and evaluation['rows'] == groups * 12
                and evaluation['counters']['official_GAGA_TEST'] == groups * 12,
                dataset + ': incomplete official scoring rows.')
        for field in ('updates', 'API_calls', 'GPU_hours', 'official_GAGA_TEST'):
            require(saved['selection_counters'][field] == 0,
                    dataset + ': selection scope changed: ' + field)
        criterion = all(means['channel'] > means[control] for control in CONTROLS)
        require(saved['primary_pass'] == criterion, dataset + ': frozen mean criterion differs.')
        passed.append(criterion)
        output[dataset] = dict(groups_per_repeat=groups, occurrences_per_repeat=occurrences,
                               unique_targets_per_repeat=unique, means_percent=means,
                               channel_minus_same_class_random_pp=saved['contrasts']['random_channel']['mean_pp'])
    require(summary['both_datasets_pass'] == all(passed), 'Joint criterion flag mismatch.')

    def table(relative):
        rows = {}
        for line in text(relative).splitlines():
            if line.startswith('|'):
                cells = [cell.strip().replace('**', '') for cell in line.strip('|').split('|')]
                if len(cells) in (3, 4):
                    rows[cells[0]] = cells[1:]
        return rows

    full_rows = table('results/channel_full/README.md')
    main_rows = table('README.md')
    labels = {'native': ('Author checkpoint', 'Released MonTi checkpoint'),
              'channel': ('Frozen two-channel retrieval', 'Teacher-selected endpoints'),
              'random_channel': ('Same-class equal-dose random', 'Random endpoints, matched classes'),
              'random_joint': ('Joint-pool equal-dose random', 'Random endpoints, pooled classes')}
    for arm, (full_label, main_label) in labels.items():
        values = [output[dataset]['means_percent'][arm] for dataset in COHORTS]
        require(full_rows.get(full_label) == ['%.4f%%' % x for x in values],
                'The detailed current-results table differs: ' + full_label)
        require(main_rows.get(main_label) == ['%.2f%%' % x for x in values],
                'The main README table differs: ' + main_label)
    require(main_rows.get('Paired gain over matched-class random') ==
            ['%+.2f percentage points' % output[d]['channel_minus_same_class_random_pp'] for d in COHORTS],
            'The main README paired-gain row differs.')
    for dataset in COHORTS:
        require(full_rows.get(dataset) == ['%+.4f' % summary['datasets'][dataset]['contrasts'][c]['mean_pp']
                                          for c in CONTROLS],
                'The detailed paired-contrast table differs: ' + dataset)
    return dict(status='passed_current_saved_summary_checks', checks=checks, datasets=output,
                both_datasets_pass=all(passed), input_sha256=hashes,
                new_model_or_dataset_calls=0, tensor_loads=0, raw_argmax_replay=False,
                independent_raw_audit=False, human_verification=False,
                scope='Published aggregate/table consistency only; original raw predictions and membership are not replayed.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    try:
        print(json.dumps(check(args.root.resolve()), indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, 'Current result check failed: %s\n' % error)


if __name__ == '__main__':
    main()
