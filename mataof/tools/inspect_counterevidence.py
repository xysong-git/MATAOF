"""Read the recent observations for a visible rule and its task template."""

from mataof.agents.learning_feedback.protocol import arguments


def inspect_counterevidence(store, args, *, cutoff, rules, target, paired_template):
    arguments(args, ('rule_id',))
    if target is not None and args['rule_id'] != target['rule_id']:
        raise ValueError('Counterevidence inspection must address its target rule')
    rule = next((r for r in rules if r['rule_id'] == args['rule_id']), None)
    if rule is None:
        raise ValueError('Rule unavailable at fixed knowledge version')
    templates = ({paired_template} if paired_template is not None else
                 set(rule['preferred_template_keys'] + rule.get('avoided_template_keys', [])))
    selected = [r for r in store.recent_template_observations(rule['scope'], cutoff=cutoff)
                if r['template_key'] in templates]
    return rule, selected
